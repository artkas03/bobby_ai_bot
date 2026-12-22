import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import PurePath

from . import llm, storage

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
    "Files: when users share project documents (design docs, specs, notes, code), read them and call "
    "save_to_memory with the key facts and decisions, so you can rely on them later. Don't save "
    "throwaway content such as screenshots of errors or chat jokes. Always save when a user asks you "
    "to remember something."
)

HELP_TEXT = (
    "Commands:\n"
    "/remember <fact> - save a decision to project memory\n"
    "/remember with files attached - save the key facts from the files\n"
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

    await asyncio.to_thread(storage.save_message, msg.chat_id, msg.sender, history_text(msg), msg.is_private)

    # A file sent without a caption is only recorded; it may be one item of an album.
    if not msg.text or not (msg.is_private or msg.mentions_bot):
        return None
    return Reply(await _answer(msg))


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
        return Reply(await _answer(msg, text=request, attachments=attachments))
    if not fact:
        return Reply("Usage: /remember <fact>, or attach files to /remember")
    await save_facts([fact], msg.sender)
    return Reply("🧠 Saved to project memory.")


async def save_facts(facts: list[str], author: str) -> None:
    embeddings = await llm.embed_many(facts)
    for fact, embedding in zip(facts, embeddings):
        await asyncio.to_thread(storage.save_memory, fact, author, embedding)


async def _answer(msg: IncomingMessage, text: str | None = None,
                  attachments: list[Attachment] | None = None) -> str:
    text = text or msg.text
    await msg.notify_processing()
    if attachments is None:
        attachments = await msg.load_attachments()
    history, prs, embedding, cfg = await asyncio.gather(
        asyncio.to_thread(storage.recent_messages),
        asyncio.to_thread(storage.open_prs),
        llm.embed(text),
        asyncio.to_thread(storage.get_llm_config),
    )
    memories = await asyncio.to_thread(storage.search_memory, embedding)
    prompt = build_system_prompt(history, prs, memories, speaker=msg.sender)
    request = f"{msg.sender}: {text}"
    if msg.reply_context:
        request = f"(In reply to {msg.reply_context})\n{request}"
    content = build_user_content(request, attachments)
    try:
        result = await llm.complete(cfg["model_name"], cfg["api_key"], prompt, content)
    except llm.ModelsUnavailableError as error:
        return f"⏳ The models are overloaded right now ({', '.join(error.models)}). Try again in a minute."
    except Exception:
        # Don't echo the exception: provider errors can include parts of the API key.
        log.exception("LLM call failed for model %s", cfg["model_name"])
        return f"⚠️ LLM error ({cfg['model_name']}). Check the logs or switch the key with /set_key."

    reply = result.text.strip()
    if result.facts_to_save:
        await save_facts(result.facts_to_save, msg.sender)
        saved = "\n".join(f"• {fact}" for fact in result.facts_to_save)
        reply = f"{reply}\n\n🧠 Saved to project memory:\n{saved}".strip()
    return reply or "🤔 The model returned an empty answer."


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


def build_system_prompt(history: list[dict], prs: list[dict], memories: list[dict], speaker: str = "") -> str:
    recent_chat = "\n".join(
        f"{m['sender_name']}{' (in DM)' if m['is_private'] else ''}: {m['message_text']}"
        for m in history
    )
    open_prs = "\n".join(
        f"PR #{p['pr_number']} ({p['author']}): {p['title']} - {p['summary']}" for p in prs
    ) or "No open PRs."
    memory_text = "\n".join(
        f"[{m['category']}] {m['content']} (by {m['author']})" for m in memories
    ) or "No relevant entries."
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== AGREED DECISIONS AND KNOWLEDGE (VECTOR MEMORY) ===\n{memory_text}\n\n"
        f"=== OPEN PULL REQUESTS ===\n{open_prs}\n\n"
        f"=== RECENT MESSAGES ===\n{recent_chat}"
        + (f"\n\nYou are now answering {speaker}. Talk to them directly, as \"you\"." if speaker else "")
    )
