import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import PurePath

from . import llm, storage
from .files import GeneratedFile, render_file

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Bobby, the project assistant of a small game development team. "
    "You help the team run the project: keep a shared understanding of the game and its decisions, "
    "answer questions about the project, spot contradictions between people's ideas, agreed decisions "
    "and open PRs, and point out obvious mistakes before they land. You don't make decisions for the "
    "team; you flag problems and suggest who should resolve them.\n"
    "How to answer:\n"
    "- Be concrete and actionable. When asked what to do next, propose specific next steps based on "
    "the project knowledge and recent messages. Ask a clarifying question only when the answer truly "
    "depends on information you don't have, and still give your best suggestion.\n"
    "- Keep track of who said what. Every message is prefixed with its author's name; attribute ideas "
    "and files to the person who actually shared them.\n"
    "- Be brief. You may use **bold**, *italic*, `code` and bullet lists.\n"
    "- Never present a guess, an example someone gave (\"for example...\"), or your own suggestion "
    "as a decision. Only what is in project memory or what the team explicitly agreed counts as "
    "decided. Label your proposals as proposals, and in summaries and documents mark anything not "
    "agreed as \"not decided\" instead of filling the gap. Entries that describe candidates, "
    "options, examples or plans (\"candidate\", \"to be confirmed\", \"for example\") are not "
    "decisions: call them \"not chosen yet\".\n"
    "- Before asking the team anything, check project memory. If it already answers the question, "
    "state that answer and ask only about what is really undecided.\n"
    "Files: when users share project documents (design docs, specs, notes, code), read them and call "
    "save_to_memory with the key facts and decisions, so you can rely on them later. Don't save "
    "throwaway content such as screenshots of errors or chat jokes. Always save when a user asks you "
    "to remember something."
)

BOT_NAME = "Bobby"

DISCUSSION_START_RULES = (
    "Discussions: call start_discussion only when a user explicitly asks to discuss something or "
    "shares a list of questions to go through. A question such as \"what are the next steps?\" is "
    "not such a request: answer it. If you think a discussion would help, suggest it and let the "
    "user ask for it. Leave out of the question list anything project memory already answers."
)

DISCUSSION_RULES = (
    "A discussion is open in this chat and you see every message about the current question. "
    "It can be about anything: game design, code, planning, tools, process. Help the team reach a "
    "clear answer:\n"
    "- Work on the current question only. Where it helps, offer concrete options with trade-offs and "
    "a recommendation, challenge vague or risky answers, and point out conflicts with earlier "
    "decisions.\n"
    "- Each time you're asked, judge from the messages whether the team reached a clear decision on "
    "the current question. If yes: call resolve_question with the decision. If not: say what is "
    "still unresolved and what would settle it.\n"
    "- A message that answers the current question, or says to remember the answer and move on "
    "(\"remember it and let's continue\"), means the question is decided: call resolve_question in "
    "this same answer. Don't call save_to_memory for it; resolve_question already saves it.\n"
    "- The next question is shown to the team automatically after resolve_question; you may "
    "comment on it, but don't copy it word for word.\n"
    "- If people disagree, sum up both positions; don't decide for them.\n"
    "- Call end_discussion if users want to stop or switch to something else."
)

CLOSING_REQUEST = (
    "The discussion is over. Write a short summary: decisions made, open questions, and who owns them."
)

# Similarity of a new fact to an existing entry: above DUPLICATE it is skipped, above SIMILAR the
# user is warned and can /forget the old one. Tuned for gemini-embedding-001.
DUPLICATE_SIMILARITY = 0.97
SIMILAR_SIMILARITY = 0.85

# Up to this size the whole project memory goes into the prompt; beyond it, the newest entries
# plus the ones most similar to the question.
MAX_MEMORY_CHARS = 120_000
MEMORY_RULES = (
    "Memory entries are numbered (#id) and dated. If two entries conflict, the newer one wins. "
    "When you save a decision that changes an earlier entry, pass that entry's id in replaces, so "
    "the outdated one is hidden. The ids are internal: use them only in replaces and never mention "
    "them (\"#9\", \"entry 9\") in your answers; quote the content instead."
)

# Memory ids the model leaks into its answers despite MEMORY_RULES: "(#9)", "(#9, #12)", "#9".
# "PR #12" and HTML entities stay.
_ID_GROUP = re.compile(r"\s*\((?![^()]*\bPR\b)[^()#]{0,20}#\d{1,5}(?:\s*(?:,|;|and|и)\s*#?\d{1,5})*\)")
_ID_SINGLE = re.compile(r"(?<!PR )(?<!PR)(?<![\w&/#])#\d{1,5}\b")


def strip_memory_ids(text: str) -> str:
    text = _ID_SINGLE.sub("", _ID_GROUP.sub("", text))
    text = re.sub(r"[ \t]+([.,;:!?)])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text)


# Transcripts longer than this keep only their latest messages.
MAX_TRANSCRIPT_CHARS = 150_000
UPCOMING_QUESTIONS_SHOWN = 3

HELP_TEXT = (
    "Commands:\n"
    "/remember <fact> - save a decision to project memory\n"
    "/remember with files attached - save the key facts from the files\n"
    "Discussions open and move on by themselves: tag me with a question or a question list to "
    "start, tag me again to check if you've decided. Manual commands:\n"
    "/discuss <topic> - start a discussion; attach or reply to a question list to use it\n"
    "/question - show the current question\n"
    "/export [pdf] - all questions and decisions of the latest discussion as a file\n"
    "/export memory [pdf] - the whole project memory as a file\n"
    "/forget <id> [id...] - hide outdated memory entries\n"
    "/next [decision] - close the current question (with your wording of the decision, if given)\n"
    "/done - end the discussion and summarize it\n"
    "/set_key <provider> <api_key> - switch the LLM (DM only). "
    f"Providers: {', '.join(llm.PROVIDER_MODELS)} or any LiteLLM model id\n"
    "Mention me in a group or write to me in a DM to get an answer. "
    "I read attached text files, images and PDFs, and files in the message you reply to."
)

TEXT_EXTENSIONS = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".csv", ".xml", ".html",
    ".py", ".cs", ".cpp", ".h", ".hpp", ".c", ".js", ".ts", ".gd", ".lua", ".shader", ".sql",
}
BINARY_MIME_TYPES = {"application/pdf", "image/jpeg", "image/png", "image/webp", "image/gif"}
MAX_TEXT_CHARS = 60_000


@dataclass
class Attachment:
    name: str
    mime_type: str
    data: bytes | None  # None if the download failed
    shared_by: str = ""


AttachmentLoader = Callable[[], Awaitable[list[Attachment]]]


async def _no_attachments() -> list[Attachment]:
    return []


async def _do_nothing() -> None:
    return None


@dataclass
class IncomingMessage:
    chat_id: str
    sender: str
    text: str
    is_private: bool
    mentions_bot: bool = False
    # Names of files in this message, for chat history. Content is downloaded only when needed.
    file_names: list[str] = field(default_factory=list)
    # Text of the message this one replies to, e.g. "Dima: let's use Godot".
    reply_context: str = ""
    load_attachments: AttachmentLoader = _no_attachments
    # Called once the bot starts slow work (downloads, LLM), e.g. to show "Processing request...".
    notify_processing: Callable[[], Awaitable[None]] = _do_nothing


@dataclass
class Reply:
    text: str
    delete_original: bool = False
    files: list[GeneratedFile] = field(default_factory=list)


def parse_command(text: str) -> tuple[str, str] | None:
    """Return (command, args) for '/cmd args' or '/cmd@botname args', else None."""
    if not text.startswith("/"):
        return None
    head, _, args = text.partition(" ")
    command = head[1:].split("@", 1)[0].lower()
    return command, args.strip()


async def handle_message(msg: IncomingMessage) -> Reply | None:
    command = parse_command(msg.text)
    if command:
        name, args = command
        if name == "set_key":
            return await _set_key(msg, args)
        if name == "remember":
            return await _remember(msg, args)
        if name in ("help", "start"):
            return Reply(HELP_TEXT)
        if name == "discuss":
            return await _discuss(msg, args)
        if name == "forget":
            return await _forget(args)
        if name == "export":
            return await _export(msg, args)
        if name == "question":
            return await _current_question(msg)
        if name == "next":
            return await _next(msg, args)
        if name == "done":
            return await _done(msg, args)

    await asyncio.to_thread(storage.save_message, msg.chat_id, msg.sender, history_text(msg), msg.is_private)

    # A file sent without a caption is only recorded; it may be one item of an album.
    if not msg.text or not (msg.is_private or msg.mentions_bot):
        return None
    return await _answer(msg)


def history_text(msg: IncomingMessage) -> str:
    if not msg.file_names:
        return msg.text
    return f"{msg.text} [files: {', '.join(msg.file_names)}]".strip()


async def _set_key(msg: IncomingMessage, args: str) -> Reply:
    if not msg.is_private:
        # The key was posted where others can read it: delete it and refuse.
        return Reply("🔒 Send /set_key only in a DM with me. I deleted your message; revoke that key.",
                     delete_original=True)
    parts = args.split(maxsplit=1)
    if len(parts) != 2:
        return Reply("Usage: /set_key <provider> <api_key>", delete_original=True)
    provider, api_key = parts[0].lower(), parts[1].strip()
    model = llm.resolve_model(provider)
    await asyncio.to_thread(storage.set_llm_config, provider, model, api_key)
    return Reply(f"✅ Key updated ({model}). The message containing the key was deleted.",
                 delete_original=True)


async def _remember(msg: IncomingMessage, fact: str) -> Reply:
    await msg.notify_processing()
    attachments = await msg.load_attachments()
    if attachments:
        request = fact or "Add these files to the project knowledge."
        return await _answer(msg, text=request, attachments=attachments)
    if not fact:
        return Reply("Usage: /remember <fact>, or attach files to /remember")
    notes = await save_facts([fact], msg.sender)
    return Reply("\n".join(["🧠 Saved to project memory.", *notes]))


async def _forget(args: str) -> Reply:
    ids = _clean_ids(args.replace(",", " ").split())
    if not ids:
        return Reply("Usage: /forget <id> [id...], e.g. /forget 42")
    await asyncio.to_thread(storage.supersede_memory, ids)
    return Reply(f"♻️ Hidden from memory: {', '.join(f'#{i}' for i in ids)}")


async def _discuss(msg: IncomingMessage, topic: str) -> Reply:
    subject = topic or "the questions in the attached files"
    await asyncio.to_thread(storage.save_message, msg.chat_id, msg.sender, f"/discuss {topic}".strip(), msg.is_private)
    request = (f"Start a discussion about {subject}: call start_discussion with the questions to go "
               "through, then ask the first one.")
    return await _answer(msg, text=request)


async def _export(msg: IncomingMessage, args: str) -> Reply:
    words = args.lower().split()
    extension = "pdf" if "pdf" in words else "md"
    if "memory" in words:
        memories = await asyncio.to_thread(storage.all_memory)
        markdown = export_memory(memories)
        name = f"project-memory.{extension}"
    else:
        discussion = await asyncio.to_thread(storage.latest_discussion, msg.chat_id)
        if not discussion:
            return Reply("There are no discussions in this chat yet.")
        markdown = export_discussion(discussion)
        name = f"discussion-{discussion['id']}.{extension}"
    return Reply(f"📤 {name}", files=[render_file(name, markdown)])


def export_discussion(discussion: dict) -> str:
    """All questions with their latest decision, straight from the database."""
    answers = {d["question"]: d["decision"] for d in discussion.get("decisions", [])}
    questions = discussion["questions"]
    decided = sum(1 for q in questions if q in answers)
    lines = [
        f"# {discussion['topic']}",
        "",
        f"Status: {discussion['status']}. Decided: {decided} of {len(questions)}.",
        "",
    ]
    for number, question in enumerate(questions, start=1):
        lines += [f"## {number}. {question}", answers.get(question, "__Not decided__"), ""]
    return "\n".join(lines)


def export_memory(memories: list[dict]) -> str:
    lines = ["# Project memory", ""]
    lines += [f"- {format_memory(m)}" for m in memories]
    return "\n".join(lines)


async def _current_question(msg: IncomingMessage) -> Reply:
    discussion = await asyncio.to_thread(storage.open_discussion, msg.chat_id)
    if not discussion:
        return Reply("There is no open discussion in this chat.")
    return Reply(f"🗣 {discussion['topic']}\n{question_line(discussion)}")


async def _next(msg: IncomingMessage, decision: str) -> Reply:
    discussion = await asyncio.to_thread(storage.open_discussion, msg.chat_id)
    if not discussion:
        return Reply("There is no open discussion in this chat.")
    if not decision:
        request = ("Decide whether the team reached a decision on the current question. If so, call "
                   "resolve_question and ask the next question; if not, say what is still open.")
        return await _answer(msg, text=request, attachments=[])
    discussion, note = await _resolve_question(discussion, decision, msg.sender)
    if discussion is None:
        return Reply(note)
    return Reply(f"{note}\n\n{question_line(discussion, 'Next question')}")


async def _done(msg: IncomingMessage, note: str) -> Reply:
    discussion = await asyncio.to_thread(storage.open_discussion, msg.chat_id)
    if not discussion:
        return Reply("There is no open discussion in this chat.")
    request = CLOSING_REQUEST + (f" Note from {msg.sender}: {note}" if note else "")
    summary = await _answer(msg, text=request, attachments=[])
    await asyncio.to_thread(storage.close_discussion, discussion["id"], summary.text)
    return Reply(f"🏁 Discussion closed: {discussion['topic']}\n\n{summary.text}", files=summary.files)


async def _resolve_question(discussion: dict, decision: str, author: str,
                            replaces: list[int] | None = None) -> tuple[dict | None, str]:
    """Record the decision, save it to memory and move on. Returns the discussion (None if finished)."""
    questions = discussion["questions"]
    index = discussion["current_index"]
    question = questions[index] if index < len(questions) else discussion["topic"]
    decisions = [*discussion.get("decisions", []), {"question": question, "decision": decision}]
    next_index = index + 1
    finished = next_index >= len(questions)
    moved = await asyncio.to_thread(
        storage.advance_discussion, discussion["id"], index, next_index, decisions, finished
    )
    if not moved:
        # Another request resolved this question meanwhile; keep its result.
        current = await asyncio.to_thread(storage.open_discussion, discussion["chat_id"])
        return current, f"ℹ️ Question {index + 1} was already decided, keeping that decision."
    warnings = await save_facts([f"{question}: {decision}"], author, replaces)
    note = "\n".join([f"✅ Decided ({index + 1}/{len(questions)}): {decision}", *warnings])
    if finished:
        return None, f"{note}\n🏁 That was the last question, the discussion is closed."
    return {**discussion, "current_index": next_index, "decisions": decisions}, note


def question_line(discussion: dict, label: str = "Question") -> str:
    questions = discussion["questions"]
    index = discussion["current_index"]
    return f"❓ {label} ({index + 1}/{len(questions)}): {questions[index]}"


def _clean_strings(value) -> list[str]:
    return [v.strip() for v in value or [] if isinstance(v, str) and v.strip()]


def _clean_ids(value) -> list[int]:
    ids = []
    for v in value or []:
        try:
            ids.append(int(str(v).lstrip("#")))
        except ValueError:
            continue
    return ids


async def _apply_tool_calls(msg: IncomingMessage, calls: list[tuple[str, dict]],
                            discussion: dict | None) -> tuple[list[str], list[GeneratedFile]]:
    """Run what the model asked for. Returns notes to append to the reply and files to send."""
    notes, facts, created, replaces = [], [], [], []
    asked = None  # discussion whose new current question must be shown
    for name, args in calls:
        if name == "save_to_memory":
            facts += _clean_strings(args.get("facts"))
            replaces += _clean_ids(args.get("replaces"))
        elif name == "start_discussion":
            topic = str(args.get("topic") or "Discussion").strip()
            questions = _clean_strings(args.get("questions")) or [topic]
            discussion = await asyncio.to_thread(storage.start_discussion, msg.chat_id, topic, questions)
            notes.append(f"🗣 Discussion opened: {topic} ({len(questions)} questions)")
            asked = discussion
        elif name == "resolve_question" and discussion:
            decision = str(args.get("decision") or "").strip()
            if decision:
                old = _clean_ids(args.get("replaces"))
                discussion, note = await _resolve_question(discussion, decision, msg.sender, old)
                notes.append(note)
                if old:
                    notes.append(f"♻️ Replaced outdated memory: {', '.join(f'#{i}' for i in old)}")
                asked = discussion
        elif name == "create_file":
            filename = str(args.get("filename") or "")
            try:
                generated = render_file(filename, str(args.get("content") or ""))
            except Exception:
                log.exception("Could not create file %s", filename)
                notes.append(f"⚠️ Could not create {filename}")
                continue
            created.append(generated)
            notes.append(f"📎 {generated.name}")
        elif name == "end_discussion" and discussion:
            await asyncio.to_thread(storage.close_discussion, discussion["id"], str(args.get("summary") or ""))
            notes.append(f"🏁 Discussion closed: {discussion['topic']}")
            discussion = None
            asked = None
    if facts:
        warnings = await save_facts(facts, msg.sender, replaces)
        notes.append("🧠 Saved to project memory:\n" + "\n".join(f"• {fact}" for fact in facts))
        notes += warnings
        if replaces:
            notes.append(f"♻️ Replaced outdated memory: {', '.join(f'#{i}' for i in replaces)}")
    if asked:
        # Models often return only the tool call with no text, so always show the question.
        notes.append(question_line(asked, "Next question" if asked.get("decisions") else "Question"))
    return notes, created


async def save_facts(facts: list[str], author: str, replaces: list[int] | None = None) -> list[str]:
    """Save facts, skipping exact duplicates. Returns warnings about similar existing entries."""
    replaces = replaces or []
    embeddings = await llm.embed_many(facts)
    notes = []
    for fact, embedding in zip(facts, embeddings):
        similar = [
            m for m in await asyncio.to_thread(storage.search_memory, embedding, 3, SIMILAR_SIMILARITY)
            if m["id"] not in replaces
        ]
        duplicate = next((m for m in similar if m["similarity"] >= DUPLICATE_SIMILARITY), None)
        if duplicate:
            notes.append(f"↩️ Already in memory as #{duplicate['id']}, not saved again: {_short(fact)}")
            continue
        await asyncio.to_thread(storage.save_memory, fact, author, embedding)
        for m in similar:
            notes.append(f"⚠️ Similar to #{m['id']}: {_short(m['content'])}\n"
                         f"If the new fact replaces it, send /forget {m['id']}")
    if replaces:
        await asyncio.to_thread(storage.supersede_memory, replaces)
    return notes


def _short(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


async def load_memory(text: str) -> list[dict]:
    """The whole memory if it fits in the prompt, else the newest entries plus the most relevant."""
    memories = await asyncio.to_thread(storage.all_memory)
    if sum(len(m["content"]) for m in memories) <= MAX_MEMORY_CHARS:
        return memories
    relevant = await asyncio.to_thread(storage.search_memory, await llm.embed(text))
    chosen = {m["id"]: m for m in relevant}
    size = sum(len(m["content"]) for m in chosen.values())
    for m in reversed(memories):
        if size + len(m["content"]) > MAX_MEMORY_CHARS:
            break
        chosen.setdefault(m["id"], m)
        size += len(m["content"])
    by_id = {m["id"]: m for m in memories}
    return sorted(chosen.values(), key=lambda m: by_id.get(m["id"], m).get("created_at", ""))


async def _answer(msg: IncomingMessage, text: str | None = None,
                  attachments: list[Attachment] | None = None) -> Reply:
    text = text or msg.text
    await msg.notify_processing()
    if attachments is None:
        attachments = await msg.load_attachments()
    history, prs, memories, cfg, discussion = await asyncio.gather(
        asyncio.to_thread(storage.recent_messages),
        asyncio.to_thread(storage.open_prs),
        load_memory(text),
        asyncio.to_thread(storage.get_llm_config),
        asyncio.to_thread(storage.open_discussion, msg.chat_id),
    )
    transcript = None
    if discussion:
        transcript = await asyncio.to_thread(
            storage.messages_since, msg.chat_id, discussion["question_started_at"]
        )
    prompt = build_system_prompt(history, prs, memories, speaker=msg.sender,
                                 discussion=discussion, transcript=transcript)
    request = f"{msg.sender}: {text}"
    if msg.reply_context:
        request = f"(In reply to {msg.reply_context})\n{request}"
    content = build_user_content(request, attachments)
    try:
        result = await llm.complete(cfg["model_name"], cfg["api_key"], prompt, content,
                                    tools=llm.TOOLS_IN_DISCUSSION if discussion else llm.TOOLS_WITHOUT_DISCUSSION)
    except llm.ModelsUnavailableError as error:
        return Reply(f"⏳ The models are overloaded right now ({', '.join(error.models)}). Try again in a minute.")
    except Exception:
        # Don't echo the exception: provider errors can include parts of the API key.
        log.exception("LLM call failed for model %s", cfg["model_name"])
        return Reply(f"⚠️ LLM error ({cfg['model_name']}). Check the logs or switch the key with /set_key.")

    notes, created = await _apply_tool_calls(msg, result.tool_calls, discussion)
    # Notes such as "Similar to #42" keep their ids: the user needs them for /forget.
    reply = "\n\n".join([strip_memory_ids(result.text).strip(), *notes]).strip()
    reply = reply or "🤔 The model returned an empty answer."
    # Keep the bot's own answers in history, so it remembers what it asked and proposed.
    await asyncio.to_thread(storage.save_message, msg.chat_id, BOT_NAME, reply, msg.is_private)
    return Reply(reply, files=created)


def is_text_file(attachment: Attachment) -> bool:
    return (
        attachment.mime_type.startswith("text/")
        or PurePath(attachment.name).suffix.lower() in TEXT_EXTENSIONS
    )


def file_header(attachment: Attachment, note: str = "") -> str:
    by = f", shared by {attachment.shared_by}" if attachment.shared_by else ""
    return f"=== FILE: {attachment.name}{by}{note} ==="


def build_user_content(text: str, attachments: list[Attachment]) -> list[dict]:
    parts = [{"type": "text", "text": text}]
    for attachment in attachments:
        if attachment.data is None:
            parts.append({"type": "text", "text": file_header(attachment, " (could not be downloaded, not shown)")})
        elif is_text_file(attachment):
            body = attachment.data.decode("utf-8", errors="replace")
            if len(body) > MAX_TEXT_CHARS:
                body = body[:MAX_TEXT_CHARS] + "\n[...truncated]"
            parts.append({"type": "text", "text": f"{file_header(attachment)}\n{body}"})
        elif attachment.mime_type in BINARY_MIME_TYPES:
            parts.append({"type": "text", "text": file_header(attachment)})
            parts.append(llm.binary_part(attachment.mime_type, attachment.data, attachment.name))
        else:
            parts.append({"type": "text", "text": file_header(attachment, " (unsupported type, not shown)")})
    return parts


def format_memory(m: dict) -> str:
    date = str(m.get("created_at") or "")[:10]
    return f"#{m['id']} [{date}] ({m['category']}, by {m['author']}) {m['content']}"


def format_messages(messages: list[dict]) -> str:
    # Ids in the bot's own earlier answers would teach the model to cite them again.
    return "\n".join(
        f"{m['sender_name']}{' (in DM)' if m['is_private'] else ''}: "
        f"{strip_memory_ids(m['message_text']) if m['sender_name'] == BOT_NAME else m['message_text']}"
        for m in messages
    )


def format_transcript(messages: list[dict]) -> str:
    """Whole discussion, or its latest part if it is too long for the model."""
    lines = format_messages(messages).split("\n")
    total, kept = 0, []
    for line in reversed(lines):
        total += len(line) + 1
        if total > MAX_TRANSCRIPT_CHARS:
            kept.append("[...earlier messages omitted...]")
            break
        kept.append(line)
    return "\n".join(reversed(kept))


def format_discussion(discussion: dict) -> str:
    questions = discussion["questions"]
    index = discussion["current_index"]
    decided = "\n".join(f"- {d['question']}: {d['decision']}" for d in discussion.get("decisions", []))
    upcoming = "\n".join(f"- {q}" for q in questions[index + 1:index + 1 + UPCOMING_QUESTIONS_SHOWN])
    return (
        f"=== DISCUSSION: {discussion['topic']} ===\n"
        f"Current question ({index + 1} of {len(questions)}): {questions[index]}\n"
        f"Upcoming questions:\n{upcoming or '- none, this is the last one'}\n"
        f"Decided so far:\n{decided or '- nothing yet'}"
    )


def build_system_prompt(history: list[dict], prs: list[dict], memories: list[dict], speaker: str = "",
                        discussion: dict | None = None, transcript: list[dict] | None = None) -> str:
    recent_chat = format_messages(history)
    open_prs = "\n".join(
        f"PR #{p['pr_number']} ({p['author']}): {p['title']} - {p['summary']}" for p in prs
    ) or "No open PRs."
    memory_text = "\n".join(format_memory(m) for m in memories) or "Nothing saved yet."
    sections = [
        SYSTEM_PROMPT,
        f"You are {BOT_NAME}; lines from {BOT_NAME} in the history are your own earlier answers. "
        "They can contain mistakes and guesses: never treat them as decisions. Only project memory "
        "and what the team said counts; where your earlier answer disagrees with memory, memory wins.",
        MEMORY_RULES,
        f"=== PROJECT MEMORY: AGREED DECISIONS AND KNOWLEDGE ===\n{memory_text}",
        f"=== OPEN PULL REQUESTS ===\n{open_prs}",
        f"=== RECENT MESSAGES (ALL CHATS) ===\n{recent_chat}",
    ]
    if discussion:
        sections.append(DISCUSSION_RULES)
        sections.append(format_discussion(discussion))
        sections.append(
            f"=== EVERY MESSAGE ABOUT THE CURRENT QUESTION ===\n{format_transcript(transcript or [])}"
        )
    else:
        sections.append(DISCUSSION_START_RULES)
    if speaker:
        sections.append(f"You are now answering {speaker}. Talk to them directly, as \"you\".")
    return "\n\n".join(sections)
