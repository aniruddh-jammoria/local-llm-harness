import httpx
import pytest

from harness.config import TelegramConfig
from harness.notify import CAPTION_LIMIT, Notifier, NotifyError, split_message
from harness.trace import Tracer

TOKEN = "123456:SECRET-TOKEN"


class FakeTelegram:
    def __init__(self, fail_with: httpx.Response | None = None) -> None:
        self.calls: list[tuple[str, httpx.Request]] = []
        self.fail_with = fail_with

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append((request.url.path.rsplit("/", 1)[-1], request))
        return self.fail_with or httpx.Response(200, json={"ok": True, "result": {}})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")


def notifier(tmp_path, transport=None, dry_run=False, tracer=None):
    return Notifier(
        TelegramConfig(), outbox=tmp_path / "outbox", dry_run=dry_run, tracer=tracer,
        transport=transport,
    )


def test_split_message_prefers_paragraphs():
    text = ("a" * 3000) + "\n\n" + ("b" * 3000)
    assert split_message(text) == ["a" * 3000, "b" * 3000]
    chunks = split_message("x" * 9000)
    assert [len(c) for c in chunks] == [4096, 4096, 808]


def test_sends_text_to_the_configured_chat(tmp_path, env):
    tg = FakeTelegram()
    notifier(tmp_path, tg.transport).telegram("hello")
    method, request = tg.calls[0]
    assert method == "sendMessage"
    assert f"/bot{TOKEN}/" in request.url.path
    assert b'"chat_id":"42"' in request.content.replace(b" ", b"")


def test_long_caption_moves_to_follow_up_messages(tmp_path, env):
    tg = FakeTelegram()
    caption = "c" * (CAPTION_LIMIT + 1)
    notifier(tmp_path, tg.transport).telegram(file=b"%PDF", filename="report.pdf", caption=caption)
    assert [m for m, _ in tg.calls] == ["sendDocument", "sendMessage"]
    assert b"caption" not in tg.calls[0][1].content


def test_short_caption_rides_with_the_photo(tmp_path, env):
    tg = FakeTelegram()
    notifier(tmp_path, tg.transport).telegram(
        file=b"png", filename="chart.png", caption="Weekly spend", as_photo=True
    )
    assert [m for m, _ in tg.calls] == ["sendPhoto"]
    assert b"Weekly spend" in tg.calls[0][1].content


def test_errors_never_leak_the_token(tmp_path, env):
    def explode(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    with pytest.raises(NotifyError) as info:
        notifier(tmp_path, httpx.MockTransport(explode)).telegram("hi")
    assert TOKEN not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__

    error = {"ok": False, "description": "chat not found"}
    rejected = FakeTelegram(httpx.Response(400, json=error))
    with pytest.raises(NotifyError, match="chat not found"):
        notifier(tmp_path, rejected.transport).telegram("hi")


def test_unconfigured_telegram_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(NotifyError, match="--dry-run"):
        notifier(tmp_path).telegram("hi")


def test_dry_run_writes_outbox_and_traces(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)  # not needed in dry run
    tracer = Tracer(tmp_path / "t.db")
    notifier(tmp_path, dry_run=True, tracer=tracer).telegram(
        "body", file=b"data", filename="r.pdf", caption="cap"
    )
    folder = next((tmp_path / "outbox").iterdir())
    assert (folder / "r.pdf").read_bytes() == b"data"
    assert (folder / "message.md").read_text() == "cap\n\n---\n\nbody"
    with tracer._conn() as c:
        row = c.execute("SELECT name, tier, result FROM tool_calls").fetchone()
    assert row["name"] == "notify.telegram" and row["result"].startswith("dry run")
