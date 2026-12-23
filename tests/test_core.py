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

    async def fake_complete(model, key, prompt, content, tools=None):
        assert "=== FILE: GDD.md ===\n# Combat is turn-based" in content[1]["text"]
        return core.llm.Completion("Done.", [("save_to_memory", {"facts": ["Combat is turn-based"]})])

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
    monkeypatch.setattr(core.storage, "open_discussion", lambda chat: None)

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


def test_model_chain_keeps_same_provider():
    chain = core.llm.model_chain("gemini/gemini-3.5-flash-lite")
    assert chain[0] == "gemini/gemini-3.5-flash-lite"
    assert len(chain) > 1 and all(m.startswith("gemini/") for m in chain)
    assert core.llm.model_chain("anthropic/claude-sonnet-5-5") == ["anthropic/claude-sonnet-5-5"]


def test_complete_falls_back_when_model_is_overloaded(monkeypatch):
    tried = []

    async def fake_once(model, *args):
        tried.append(model)
        if len(tried) == 1:
            raise core.llm.litellm.ServiceUnavailableError("busy", llm_provider="gemini", model=model)
        return core.llm.Completion("ok")

    monkeypatch.setattr(core.llm, "_complete_once", fake_once)
    result = asyncio.run(core.llm.complete("gemini/gemini-3.5-flash-lite", "k", "p", []))
    assert result.text == "ok" and len(tried) == 2


def test_complete_raises_when_all_models_fail(monkeypatch):
    async def fake_once(model, *args):
        raise core.llm.litellm.ServiceUnavailableError("busy", llm_provider="gemini", model=model)

    monkeypatch.setattr(core.llm, "_complete_once", fake_once)
    try:
        asyncio.run(core.llm.complete("gemini/gemini-3.5-flash-lite", "k", "p", []))
    except core.llm.ModelsUnavailableError as error:
        assert error.models[0] == "gemini/gemini-3.5-flash-lite"
    else:
        raise AssertionError("expected ModelsUnavailableError")


def test_failed_download_is_mentioned_not_fatal():
    parts = core.build_user_content("A: read", [core.Attachment("GDD.md", "text/markdown", None, "Dima")])
    assert parts[1]["text"] == "=== FILE: GDD.md, shared by Dima (could not be downloaded, not shown) ==="


def _stub_answer_deps(monkeypatch, discussion=None, transcript=None, prompts=None, saved_messages=None,
                      completion=None, store=None):
    store = store if store is not None else {}

    async def fake_complete(model, key, prompt, content, tools=None):
        if prompts is not None:
            prompts.append(prompt)
        return completion or core.llm.Completion("Question 1: which engine?")

    async def fake_embed(text):
        return [0.0]

    async def fake_embed_many(texts):
        return [[0.0] for _ in texts]

    monkeypatch.setattr(core.llm, "complete", fake_complete)
    monkeypatch.setattr(core.llm, "embed", fake_embed)
    monkeypatch.setattr(core.llm, "embed_many", fake_embed_many)
    monkeypatch.setattr(core.storage, "save_message",
                        lambda *a: saved_messages.append(a) if saved_messages is not None else None)
    monkeypatch.setattr(core.storage, "recent_messages", lambda: [])
    monkeypatch.setattr(core.storage, "open_prs", lambda: [])
    monkeypatch.setattr(core.storage, "search_memory", lambda e: [])
    monkeypatch.setattr(core.storage, "get_llm_config", lambda: {"model_name": "m", "api_key": "k"})
    monkeypatch.setattr(core.storage, "open_discussion", lambda chat: discussion)
    monkeypatch.setattr(core.storage, "messages_since", lambda chat, since: transcript or [])
    monkeypatch.setattr(core.storage, "save_memory", lambda *a: store.setdefault("memory", []).append(a))
    monkeypatch.setattr(core.storage, "start_discussion",
                        lambda *a: store.setdefault("started", []).append(a) or
                        {"id": 1, "topic": a[1], "questions": a[2], "current_index": 0, "decisions": []})
    monkeypatch.setattr(core.storage, "advance_discussion", lambda *a: store.setdefault("advanced", []).append(a))
    monkeypatch.setattr(core.storage, "close_discussion", lambda *a: store.setdefault("closed", []).append(a))
    return store


def _discussion(index=0, questions=("Engine?", "Camera?")):
    return {"id": 7, "topic": "Tech", "questions": list(questions), "current_index": index,
            "decisions": [], "question_started_at": "2026-12-22T00:00:00Z"}


def test_bot_answer_is_saved_to_history(monkeypatch):
    saved = []
    _stub_answer_deps(monkeypatch, saved_messages=saved)
    msg = IncomingMessage(chat_id="1", sender="Artem", text="what next?", is_private=True)
    asyncio.run(core.handle_message(msg))
    assert saved[-1] == ("1", "Bobby", "Question 1: which engine?", True)


def test_model_opens_discussion_from_a_tag(monkeypatch):
    completion = core.llm.Completion("Let's start. Engine?",
                                     [("start_discussion", {"topic": "Tech", "questions": ["Engine?", "Camera?"]})])
    store = _stub_answer_deps(monkeypatch, completion=completion)
    msg = IncomingMessage(chat_id="1", sender="Artem", text="@bobby_bot let's discuss these", is_private=False,
                          mentions_bot=True)
    reply = asyncio.run(core.handle_message(msg))
    assert store["started"] == [("1", "Tech", ["Engine?", "Camera?"])]
    assert "Discussion opened: Tech (2 questions)" in reply.text
    assert reply.text.endswith("❓ Question (1/2): Engine?")


def test_discussion_prompt_has_current_question_and_whole_transcript(monkeypatch):
    prompts = []
    transcript = [{"sender_name": f"U{i}", "message_text": f"msg {i}", "is_private": False} for i in range(300)]
    _stub_answer_deps(monkeypatch, discussion=_discussion(), transcript=transcript, prompts=prompts)
    msg = IncomingMessage(chat_id="1", sender="Artem", text="@bobby_bot ok?", is_private=False, mentions_bot=True)
    asyncio.run(core.handle_message(msg))
    assert "Current question (1 of 2): Engine?" in prompts[0]
    assert "U0: msg 0" in prompts[0] and "U299: msg 299" in prompts[0]


def test_model_resolves_question_and_moves_on(monkeypatch):
    completion = core.llm.Completion("Unity it is. Next: camera?", [("resolve_question", {"decision": "Unity"})])
    store = _stub_answer_deps(monkeypatch, discussion=_discussion(), completion=completion)
    msg = IncomingMessage(chat_id="1", sender="Artem", text="@bobby_bot decided?", is_private=False, mentions_bot=True)
    reply = asyncio.run(core.handle_message(msg))
    assert store["advanced"] == [(7, 1, [{"question": "Engine?", "decision": "Unity"}], False)]
    assert store["memory"][0][0] == "Engine?: Unity"
    assert "Decided (1/2): Unity" in reply.text
    assert reply.text.endswith("❓ Next question (2/2): Camera?")


def test_last_question_closes_discussion(monkeypatch):
    store = _stub_answer_deps(monkeypatch, discussion=_discussion(index=1))
    msg = IncomingMessage(chat_id="1", sender="Artem", text="/next Third person", is_private=False)
    reply = asyncio.run(core.handle_message(msg))
    assert store["advanced"][0][3] is True
    assert "last question" in reply.text


def test_manual_next_shows_next_question(monkeypatch):
    _stub_answer_deps(monkeypatch, discussion=_discussion())
    msg = IncomingMessage(chat_id="1", sender="Artem", text="/next Unity", is_private=False)
    reply = asyncio.run(core.handle_message(msg))
    assert reply.text.endswith("❓ Next question (2/2): Camera?")


def test_done_closes_with_summary(monkeypatch):
    store = _stub_answer_deps(monkeypatch, discussion=_discussion())
    reply = asyncio.run(core.handle_message(IncomingMessage(chat_id="1", sender="A", text="/done", is_private=False)))
    assert store["closed"] == [(7, "Question 1: which engine?")]
    assert reply.text.startswith("🏁 Discussion closed: Tech")


def test_long_transcript_keeps_latest_messages():
    messages = [{"sender_name": "U", "message_text": "x" * 1000, "is_private": False} for _ in range(400)]
    text = core.format_transcript(messages)
    assert text.startswith("[...earlier messages omitted...]")
    assert len(text) <= core.MAX_TRANSCRIPT_CHARS + 100


def test_question_command_shows_current_question(monkeypatch):
    _stub_answer_deps(monkeypatch, discussion=_discussion(index=1))
    reply = asyncio.run(core.handle_message(IncomingMessage(chat_id="1", sender="A", text="/question", is_private=False)))
    assert reply.text == "🗣 Tech\n❓ Question (2/2): Camera?"


def test_tool_only_answer_still_shows_first_question(monkeypatch):
    completion = core.llm.Completion("", [("start_discussion", {"topic": "GDD", "questions": ["Genre?"]})])
    _stub_answer_deps(monkeypatch, completion=completion)
    msg = IncomingMessage(chat_id="1", sender="A", text="@bobby_bot here is the list", is_private=False,
                          mentions_bot=True)
    reply = asyncio.run(core.handle_message(msg))
    assert reply.text == "🗣 Discussion opened: GDD (1 questions)\n\n❓ Question (1/1): Genre?"


def test_tools_depend_on_open_discussion(monkeypatch):
    seen = []

    async def capture(model, key, prompt, content, tools=None):
        seen.append([t["function"]["name"] for t in tools])
        return core.llm.Completion("ok")

    for discussion in (None, _discussion()):
        _stub_answer_deps(monkeypatch, discussion=discussion)
        monkeypatch.setattr(core.llm, "complete", capture)
        asyncio.run(core.handle_message(IncomingMessage(chat_id="1", sender="A", text="hi", is_private=True)))
    assert seen[0] == ["save_to_memory", "start_discussion", "create_file"]
    assert seen[1] == ["resolve_question", "end_discussion", "save_to_memory", "create_file"]


def test_model_creates_file(monkeypatch):
    completion = core.llm.Completion("Here it is.", [("create_file", {"filename": "plan.pdf", "content": "# План"})])
    _stub_answer_deps(monkeypatch, completion=completion)
    reply = asyncio.run(core.handle_message(IncomingMessage(chat_id="1", sender="A", text="pdf please", is_private=True)))
    assert [f.name for f in reply.files] == ["plan.pdf"]
    assert reply.files[0].data.startswith(b"%PDF")
    assert "📎 plan.pdf" in reply.text
