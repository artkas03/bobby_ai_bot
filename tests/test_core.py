import asyncio

from bobby import core
from bobby.core import IncomingMessage, parse_command


def test_parse_command():
    assert parse_command("/remember use ECS") == ("remember", "use ECS")
    assert parse_command("/remember@bobby_bot use ECS") == ("remember", "use ECS")
    assert parse_command("hello") is None


def test_build_system_prompt_with_empty_data():
    prompt = core.build_system_prompt([], [], [])
    assert "No open PRs." in prompt
    assert "No relevant entries." in prompt


def test_set_key_in_group_is_refused_and_deleted(monkeypatch):
    called = []
    monkeypatch.setattr(core.storage, "set_llm_config", lambda *a: called.append(a))
    msg = IncomingMessage(chat_id="1", sender="A", text="/set_key gemini secret", is_private=False)
    reply = asyncio.run(core.handle_message(msg))
    assert reply.delete_original
    assert called == []


def test_set_key_in_dm_saves_config(monkeypatch):
    called = []
    monkeypatch.setattr(core.storage, "set_llm_config", lambda *a: called.append(a))
    msg = IncomingMessage(chat_id="1", sender="A", text="/set_key gemini secret", is_private=True)
    reply = asyncio.run(core.handle_message(msg))
    assert reply.delete_original
    assert called == [("gemini", core.llm.PROVIDER_MODELS["gemini"], "secret")]


def test_group_message_without_mention_is_only_saved(monkeypatch):
    saved = []
    monkeypatch.setattr(core.storage, "save_message", lambda *a: saved.append(a))
    msg = IncomingMessage(chat_id="1", sender="A", text="hi", is_private=False)
    assert asyncio.run(core.handle_message(msg)) is None
    assert saved == [("1", "A", "hi", False)]
