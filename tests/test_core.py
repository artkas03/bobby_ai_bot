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


def test_build_user_content_handles_text_images_and_unknown_files():
    parts = core.build_user_content("A: read this", [
        core.Attachment("GDD.md", "application/octet-stream", "# Design".encode()),
        core.Attachment("shot.png", "image/png", b"\x89PNG"),
        core.Attachment("build.zip", "application/zip", b"PK"),
    ])
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert "=== FILE: GDD.md ===\n# Design" in texts
    assert any(p["type"] == "image_url" for p in parts)
    assert any("build.zip (unsupported type" in t for t in texts)


def test_file_without_caption_is_recorded_but_not_answered(monkeypatch):
    saved = []
    monkeypatch.setattr(core.storage, "save_message", lambda *a: saved.append(a))
    msg = IncomingMessage(chat_id="1", sender="A", text="", is_private=True, file_names=["GDD.md"])
    assert asyncio.run(core.handle_message(msg)) is None
    assert saved == [("1", "A", "[files: GDD.md]", True)]


def test_facts_from_model_are_saved(monkeypatch):
    saved = []

    async def fake_complete(model, key, prompt, content):
        assert "=== FILE: GDD.md ===\n# Combat is turn-based" in content[1]["text"]
        return core.llm.Completion("Done.", ["Combat is turn-based"])

    async def fake_embed_many(texts):
        return [[0.0] for _ in texts]

    async def fake_embed(text):
        return [0.0]

    async def attachments():
        return [core.Attachment("GDD.md", "text/markdown", b"# Combat is turn-based")]

    monkeypatch.setattr(core.llm, "complete", fake_complete)
    monkeypatch.setattr(core.llm, "embed_many", fake_embed_many)
    monkeypatch.setattr(core.llm, "embed", fake_embed)
    monkeypatch.setattr(core.storage, "save_message", lambda *a: None)
    monkeypatch.setattr(core.storage, "recent_messages", lambda: [])
    monkeypatch.setattr(core.storage, "open_prs", lambda: [])
    monkeypatch.setattr(core.storage, "search_memory", lambda e: [])
    monkeypatch.setattr(core.storage, "get_llm_config", lambda: {"model_name": "m", "api_key": "k"})
    monkeypatch.setattr(core.storage, "save_memory", lambda *a: saved.append(a))

    msg = IncomingMessage(chat_id="1", sender="A", text="add to project knowledge", is_private=True,
                          load_attachments=attachments)
    reply = asyncio.run(core.handle_message(msg))
    assert saved == [("Combat is turn-based", "A", [0.0])]
    assert "Saved to project memory" in reply.text


def test_prompt_names_the_speaker_and_file_author():
    prompt = core.build_system_prompt([], [], [], speaker="Artem")
    assert "You are now answering Artem" in prompt
    parts = core.build_user_content("Artem: read", [core.Attachment("GDD.md", "text/markdown", b"x", "Dima")])
    assert parts[1]["text"].startswith("=== FILE: GDD.md, shared by Dima ===")
