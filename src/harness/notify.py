"""Notifications. Telegram today; other channels can be added as more methods.

In dry-run mode nothing is sent: messages and files go to the outbox folder instead.
Every send is recorded in the trace as an `external` tool call.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from .config import TelegramConfig
from .trace import Tracer

TELEGRAM_API = "https://api.telegram.org"
CAPTION_LIMIT = 1024  # Telegram's limit on a media caption
MESSAGE_LIMIT = 4096  # ...and on a text message


class NotifyError(RuntimeError):
    """A notification could not be delivered."""


def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split text into chunks under `limit`, preferring paragraph, then line, then word breaks."""
    chunks: list[str] = []
    rest = text.strip()
    while len(rest) > limit:
        cut = -1
        for sep in ("\n\n", "\n", " "):
            cut = rest.rfind(sep, 0, limit)
            if cut >= limit // 2:
                break
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


class Notifier:
    def __init__(
        self,
        telegram: TelegramConfig,
        *,
        outbox: Path,
        dry_run: bool = False,
        tracer: Tracer | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = telegram
        self.outbox = outbox
        self.dry_run = dry_run
        self.tracer = tracer
        self.transport = transport

    def telegram(
        self,
        text: str | None = None,
        *,
        file: Path | bytes | None = None,
        filename: str | None = None,
        caption: str | None = None,
        as_photo: bool = False,
    ) -> None:
        """Send text and/or a file (document, or photo with as_photo=True).

        A caption over Telegram's 1024-character limit is sent as follow-up messages
        instead; text over 4096 characters is split across several messages.
        """
        if not text and file is None:
            raise ValueError("nothing to send: give text and/or file")
        data, name = _read_file(file, filename) if file is not None else (None, None)
        summary = {"text_chars": len(text or ""), "file": name, "caption_chars": len(caption or "")}
        start = time.perf_counter()
        try:
            if self.dry_run:
                result = f"dry run: saved to {self._to_outbox(text, data, name, caption)}"
                print(f"[notify] {result}", file=sys.stderr)
            else:
                result = self._send_telegram(text, data, name, caption, as_photo)
        except NotifyError as e:
            self._trace(summary, str(e), start, is_error=True)
            raise
        self._trace(summary, result, start, is_error=False)

    # -- internals --------------------------------------------------------------------

    def _send_telegram(
        self,
        text: str | None,
        data: bytes | None,
        name: str | None,
        caption: str | None,
        as_photo: bool,
    ) -> str:
        credentials = self.config.credentials()
        if credentials is None:
            raise NotifyError(
                f"Telegram is not configured: set {self.config.bot_token_env} and "
                f"{self.config.chat_id_env} (for example in the project's .env), "
                "or use --dry-run"
            )
        token, chat_id = credentials
        sent: list[str] = []
        messages: list[str] = []
        with httpx.Client(
            base_url=f"{TELEGRAM_API}/bot{token}", timeout=60, transport=self.transport
        ) as http:
            if data is not None:
                method, field_name = (
                    ("sendPhoto", "photo") if as_photo else ("sendDocument", "document")
                )
                form = {"chat_id": chat_id}
                if caption and len(caption) <= CAPTION_LIMIT:
                    form["caption"] = caption
                elif caption:
                    messages += split_message(caption)
                self._call(http, method, data=form, files={field_name: (name, data)})
                sent.append(f"{field_name} {name}")
            if text:
                messages += split_message(text)
            for message in messages:
                self._call(http, "sendMessage", json={"chat_id": chat_id, "text": message})
            if messages:
                sent.append(f"{len(messages)} message(s)")
        return "sent " + ", ".join(sent)

    @staticmethod
    def _call(http: httpx.Client, method: str, **kwargs: object) -> None:
        try:
            r = http.post(f"/{method}", **kwargs)  # type: ignore[arg-type]
        except httpx.HTTPError as e:
            # `from None`: the chained exception's URL contains the bot token.
            raise NotifyError(f"Telegram {method} failed: {type(e).__name__}") from None
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200 or not body.get("ok"):
            detail = body.get("description", "")
            raise NotifyError(f"Telegram {method} failed: HTTP {r.status_code} {detail}".strip())

    def _to_outbox(
        self, text: str | None, data: bytes | None, name: str | None, caption: str | None
    ) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder = self.outbox / stamp
        folder.mkdir(parents=True, exist_ok=True)
        if data is not None and name:
            (folder / name).write_bytes(data)
        body = "\n\n---\n\n".join(p for p in (caption, text) if p)
        if body:
            (folder / "message.md").write_text(body, encoding="utf-8")
        return folder

    def _trace(self, summary: dict, result: str, start: float, *, is_error: bool) -> None:
        if self.tracer is None:
            return
        self.tracer.log_tool(
            name="notify.telegram",
            tier="external",
            arguments=json.dumps(summary),
            result=result,
            approved=None,
            latency_ms=(time.perf_counter() - start) * 1000,
            is_error=is_error,
        )


def _read_file(file: Path | bytes, filename: str | None) -> tuple[bytes, str]:
    if isinstance(file, bytes):
        return file, filename or "attachment.bin"
    path = Path(file)
    return path.read_bytes(), filename or path.name
