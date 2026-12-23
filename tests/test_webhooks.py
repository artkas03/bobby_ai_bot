import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from bobby.app import app
from bobby.core import Reply
from bobby.platforms import github, telegram

client = TestClient(app)


def tg_update(text="hi", user_id=1, chat_type="private"):
    return {
        "update_id": 1,
        "message": {
            "message_id": 10,
            "from": {"id": user_id, "first_name": "A"},
            "chat": {"id": 5, "type": chat_type},
            "text": text,
        },
    }


def test_telegram_rejects_missing_secret():
    assert client.post("/tg-webhook", json=tg_update()).status_code == 403


def test_telegram_ignores_unknown_user_and_stickers(monkeypatch):
    handled = []

    async def fake_handle(msg):
        handled.append(msg)

    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    headers = {"X-Telegram-Bot-Api-Secret-Token": "tg-secret"}
    client.post("/tg-webhook", json=tg_update(user_id=999), headers=headers)
    sticker = tg_update()
    del sticker["message"]["text"]
    client.post("/tg-webhook", json=sticker, headers=headers)
    assert handled == []


def test_telegram_detects_mention_and_splits_long_reply(monkeypatch):
    seen, sent = [], []

    async def fake_handle(msg):
        seen.append(msg)
        return Reply("x" * 5000)

    async def fake_call(method, data):
        sent.append((method, data))
        return {"ok": True}

    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    monkeypatch.setattr(telegram, "call_api", fake_call)
    res = client.post(
        "/tg-webhook",
        json=tg_update("hey @BOBBY_bot", chat_type="group"),
        headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"},
    )
    assert res.status_code == 200
    assert seen[0].mentions_bot
    assert [len(d["text"]) for _, d in sent] == [3500, 1500]
    assert all(d["parse_mode"] == "HTML" for _, d in sent)


def test_github_pr_event_is_stored(monkeypatch):
    stored = []
    monkeypatch.setattr(github.storage, "upsert_pr", lambda *a: stored.append(a))
    body = json.dumps({
        "repository": {"full_name": "me/game"},
        "pull_request": {"number": 7, "user": {"login": "dev"}, "title": "Add inventory",
                         "body": "Adds slots", "state": "closed", "merged": True},
    }).encode()
    sig = "sha256=" + hmac.new(b"gh-secret", body, hashlib.sha256).hexdigest()
    res = client.post("/github-webhook", content=body,
                      headers={"X-Hub-Signature-256": sig, "X-GitHub-Event": "pull_request"})
    assert res.status_code == 200
    assert stored == [("me/game", 7, "dev", "Add inventory", "Adds slots", "merged")]


def test_github_rejects_bad_signature():
    res = client.post("/github-webhook", content=b"{}",
                      headers={"X-Hub-Signature-256": "sha256=bad", "X-GitHub-Event": "pull_request"})
    assert res.status_code == 403


def test_caption_mention_triggers_bot_and_collects_album_and_reply_files(monkeypatch):
    seen, stored = [], []
    monkeypatch.setattr(telegram, "MEDIA_GROUP_WAIT_SECONDS", 0)
    monkeypatch.setattr(telegram.storage, "save_files", lambda *a: stored.append(a))
    monkeypatch.setattr(telegram.storage, "media_group_files", lambda chat, group: [
        {"file_id": "f1", "file_name": "CLAUDE.md", "mime_type": "text/markdown", "file_size": 10},
        {"file_id": "f2", "file_name": "START_HERE.md", "mime_type": "text/markdown", "file_size": 10},
    ])

    async def fake_download(file_id):
        return file_id.encode()

    async def fake_handle(msg):
        seen.append((msg, await msg.load_attachments()))

    monkeypatch.setattr(telegram, "download_file", fake_download)
    monkeypatch.setattr(telegram, "handle_message", fake_handle)

    update = tg_update(chat_type="group")
    message = update["message"]
    del message["text"]
    message["caption"] = "@bobby_bot analyze these"
    message["media_group_id"] = "g1"
    message["document"] = {"file_id": "f2", "file_name": "START_HERE.md", "mime_type": "text/markdown"}
    message["reply_to_message"] = {
        "message_id": 3, "from": {"id": 2}, "chat": message["chat"],
        "document": {"file_id": "f0", "file_name": "GDD.md", "mime_type": "text/markdown"},
    }
    res = client.post("/tg-webhook", json=update, headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"})

    assert res.status_code == 200
    assert stored[0][2] == "g1"
    msg, attachments = seen[0]
    assert msg.mentions_bot and msg.text == "@bobby_bot analyze these"
    assert sorted((a.name, a.shared_by) for a in attachments) == [
        ("CLAUDE.md", "A"), ("GDD.md", "Dev"), ("START_HERE.md", "A"),
    ]


def test_reply_text_is_passed_as_context(monkeypatch):
    seen = []

    async def fake_handle(msg):
        seen.append(msg)

    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    update = tg_update("is this ok?")
    update["message"]["reply_to_message"] = {
        "message_id": 3, "from": {"id": 2, "first_name": "Dima"}, "chat": update["message"]["chat"],
        "text": "Let's switch to Godot",
    }
    client.post("/tg-webhook", json=update, headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"})
    assert seen[0].reply_context == "Dima: Let's switch to Godot"


def test_placeholder_is_deleted_before_answer(monkeypatch):
    calls = []

    async def fake_call(method, data):
        calls.append((method, data.get("text"), data.get("message_id")))
        return {"ok": True, "result": {"message_id": 42}}

    async def fake_handle(msg):
        await msg.notify_processing()
        await msg.notify_processing()  # second call must not send another placeholder
        return Reply("**Done**")

    monkeypatch.setattr(telegram, "call_api", fake_call)
    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    client.post("/tg-webhook", json=tg_update(), headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"})
    assert calls == [
        ("sendMessage", telegram.PROCESSING_TEXT, None),
        ("deleteMessage", None, 42),
        ("sendMessage", "<b>Done</b>", None),
    ]


def test_plain_text_fallback_when_html_is_rejected(monkeypatch):
    sent = []

    async def fake_call(method, data):
        sent.append(data)
        return {"ok": "parse_mode" not in data}

    monkeypatch.setattr(telegram, "call_api", fake_call)
    import asyncio
    asyncio.run(telegram.send_text("5", "**x"))
    assert [d.get("parse_mode") for d in sent] == ["HTML", None]
    assert sent[1]["text"] == "**x"


def test_failed_placeholder_does_not_block_answer(monkeypatch):
    sent = []

    async def fake_call(method, data):
        if data.get("text") == telegram.PROCESSING_TEXT:
            raise telegram.httpx.ConnectError("boom")
        sent.append((method, data.get("text")))
        return {"ok": True, "result": {"message_id": 1}}

    async def fake_handle(msg):
        await msg.notify_processing()
        return Reply("answer")

    monkeypatch.setattr(telegram, "call_api", fake_call)
    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    client.post("/tg-webhook", json=tg_update(), headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"})
    assert sent == [("sendMessage", "answer")]


def test_download_retries_network_errors(monkeypatch):
    import asyncio
    attempts = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def request(self, method, url, **kwargs):
            attempts.append(method)
            if len(attempts) < 3:
                raise telegram.httpx.ConnectError("tls")
            return telegram.httpx.Response(200, content=b"data", request=telegram.httpx.Request(method, url))

    async def fake_call(method, data):
        return {"ok": True, "result": {"file_path": "docs/a.md"}}

    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(telegram.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(telegram.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(telegram, "call_api", fake_call)
    assert asyncio.run(telegram.download_file("f1")) == b"data"
    assert attempts == ["GET", "GET", "GET"]


def test_generated_files_are_sent_as_documents(monkeypatch):
    from bobby.files import GeneratedFile
    docs = []

    async def fake_call(method, data):
        return {"ok": True, "result": {"message_id": 1}}

    async def fake_doc(chat_id, name, data):
        docs.append((chat_id, name, data))

    async def fake_handle(msg):
        return Reply("📎 a.txt", files=[GeneratedFile("a.txt", b"hi")])

    monkeypatch.setattr(telegram, "call_api", fake_call)
    monkeypatch.setattr(telegram, "send_document", fake_doc)
    monkeypatch.setattr(telegram, "handle_message", fake_handle)
    client.post("/tg-webhook", json=tg_update(), headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret"})
    assert docs == [("5", "a.txt", b"hi")]
