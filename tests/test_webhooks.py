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
    assert [len(d["text"]) for _, d in sent] == [4096, 904]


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
