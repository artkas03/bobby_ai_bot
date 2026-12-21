import asyncio
import logging
from dataclasses import dataclass

from . import llm, storage

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Bobby, the synchronizer of a small game development team. "
    "Your job: keep the developers in sync, spot contradictions between their ideas and agreed decisions, "
    "and warn about conflicts with open PRs. You don't make decisions for the team; you point out "
    "mismatches and ask who should resolve them. Answer briefly and to the point."
)

HELP_TEXT = (
    "Commands:\n"
    "/remember <fact> - save a decision to project memory\n"
    "/set_key <provider> <api_key> - switch the LLM (DM only). "
    f"Providers: {', '.join(llm.PROVIDER_MODELS)} or any LiteLLM model id\n"
    "Mention me in a group or write to me in a DM to get an answer."
)


@dataclass
class IncomingMessage:
    chat_id: str
    sender: str
    text: str
    is_private: bool
    mentions_bot: bool = False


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

    await asyncio.to_thread(storage.save_message, msg.chat_id, msg.sender, msg.text, msg.is_private)

    if not (msg.is_private or msg.mentions_bot):
        return None
    return Reply(await _answer(msg))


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
    if not fact:
        return Reply("Usage: /remember <fact>")
    embedding = await llm.embed(fact)
    await asyncio.to_thread(storage.save_memory, fact, msg.sender, embedding)
    return Reply("🧠 Saved to project memory.")


async def _answer(msg: IncomingMessage) -> str:
    history, prs, embedding, cfg = await asyncio.gather(
        asyncio.to_thread(storage.recent_messages),
        asyncio.to_thread(storage.open_prs),
        llm.embed(msg.text),
        asyncio.to_thread(storage.get_llm_config),
    )
    memories = await asyncio.to_thread(storage.search_memory, embedding)
    prompt = build_system_prompt(history, prs, memories)
    try:
        return await llm.complete(cfg["model_name"], cfg["api_key"], prompt, f"{msg.sender}: {msg.text}")
    except Exception:
        # Don't echo the exception: provider errors can include parts of the API key.
        log.exception("LLM call failed for model %s", cfg["model_name"])
        return f"⚠️ LLM error ({cfg['model_name']}). Check the logs or switch the key with /set_key."


def build_system_prompt(history: list[dict], prs: list[dict], memories: list[dict]) -> str:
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
    )
