from datetime import datetime, timezone
from functools import lru_cache

from supabase import Client, create_client

from .config import settings

HISTORY_LIMIT = 40
# Upper bound for one discussion's messages passed to the model.
DISCUSSION_MESSAGE_LIMIT = 1000
MEMORY_MATCH_THRESHOLD = 0.45
MEMORY_MATCH_COUNT = 30


@lru_cache(maxsize=1)
def client() -> Client:
    return create_client(settings.supabase_url, settings.supabase_key)


def get_llm_config() -> dict:
    res = client().table("bot_config").select("*").eq("id", 1).execute()
    if not res.data:
        raise RuntimeError("bot_config has no row with id=1. Run sql/schema.sql and /set_key first.")
    return res.data[0]


def set_llm_config(provider: str, model_name: str, api_key: str) -> None:
    client().table("bot_config").upsert(
        {"id": 1, "provider": provider, "model_name": model_name, "api_key": api_key}
    ).execute()


def save_message(chat_id: str, sender: str, text: str, is_private: bool) -> None:
    client().table("chat_history").insert(
        {"chat_id": chat_id, "sender_name": sender, "message_text": text, "is_private": is_private}
    ).execute()


def recent_messages(limit: int = HISTORY_LIMIT) -> list[dict]:
    """Latest messages across all chats, oldest first.

    History is shared on purpose: the bot should see what each developer said,
    including in DMs, to spot contradictions between them.
    """
    res = (
        client()
        .table("chat_history")
        .select("sender_name, message_text, is_private")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return list(reversed(res.data))


def save_memory(content: str, author: str, embedding: list[float], category: str = "decision") -> None:
    client().table("project_memory").insert(
        {"category": category, "content": content, "author": author, "embedding": embedding}
    ).execute()


def search_memory(embedding: list[float], count: int = MEMORY_MATCH_COUNT,
                  threshold: float = MEMORY_MATCH_THRESHOLD) -> list[dict]:
    res = client().rpc(
        "match_memory",
        {"query_embedding": embedding, "match_threshold": threshold, "match_count": count},
    ).execute()
    return res.data


def all_memory() -> list[dict]:
    """Every current (not superseded) memory entry, oldest first."""
    res = (
        client()
        .table("project_memory")
        .select("id, category, content, author, created_at")
        .is_("superseded_at", "null")
        .order("created_at")
        .execute()
    )
    return res.data


def supersede_memory(ids: list[int]) -> None:
    """Mark entries as outdated; they stay in the table but are no longer shown to the model."""
    client().table("project_memory").update({"superseded_at": _now()}).in_("id", ids).execute()


def open_prs() -> list[dict]:
    return client().table("active_prs").select("*").eq("status", "open").execute().data


def upsert_pr(repo: str, pr_number: int, author: str, title: str, summary: str, status: str) -> None:
    client().table("active_prs").upsert(
        {
            "repo": repo,
            "pr_number": pr_number,
            "author": author,
            "title": title,
            "summary": summary,
            "status": status,
        },
        on_conflict="repo,pr_number",
    ).execute()


def save_files(chat_id: str, message_id: int, media_group_id: str | None, files: list[dict]) -> None:
    """Remember file ids so a later message (album caption, reply) can find them."""
    client().table("chat_files").upsert(
        [
            {"chat_id": chat_id, "message_id": message_id, "media_group_id": media_group_id, **f}
            for f in files
        ],
        on_conflict="chat_id,message_id,file_id",
    ).execute()


def media_group_files(chat_id: str, media_group_id: str) -> list[dict]:
    res = (
        client()
        .table("chat_files")
        .select("file_id, file_name, mime_type, file_size")
        .eq("chat_id", chat_id)
        .eq("media_group_id", media_group_id)
        .order("message_id")
        .execute()
    )
    return res.data


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_discussion(chat_id: str) -> dict | None:
    res = (
        client()
        .table("discussions")
        .select("*")
        .eq("chat_id", chat_id)
        .order("started_at", desc=True)
        .limit(1)
        .execute()
    )
    return res.data[0] if res.data else None


def open_discussion(chat_id: str) -> dict | None:
    res = (
        client()
        .table("discussions")
        .select("*")
        .eq("chat_id", chat_id)
        .eq("status", "open")
        .limit(1)
        .execute()
    )
    return res.data[0] if res.data else None


def start_discussion(chat_id: str, topic: str, questions: list[str]) -> dict:
    """Open a discussion in the chat, closing the previous one if it is still open."""
    now = _now()
    client().table("discussions").update({"status": "closed", "closed_at": now}) \
        .eq("chat_id", chat_id).eq("status", "open").execute()
    res = client().table("discussions").insert(
        {"chat_id": chat_id, "topic": topic, "questions": questions, "question_started_at": now}
    ).execute()
    return res.data[0]


def advance_discussion(discussion_id: int, expected_index: int, next_index: int,
                       decisions: list[dict], finished: bool) -> bool:
    """Move from question ``expected_index`` to ``next_index``; its transcript starts now.

    Returns False if another request already moved the discussion on (two overlapping webhook
    calls), so a stale request can't roll the counter back.
    """
    now = _now()
    update = {"current_index": next_index, "decisions": decisions, "question_started_at": now}
    if finished:
        update.update({"status": "closed", "closed_at": now})
    res = (
        client()
        .table("discussions")
        .update(update)
        .eq("id", discussion_id)
        .eq("current_index", expected_index)
        .eq("status", "open")
        .execute()
    )
    return bool(res.data)


def close_discussion(discussion_id: int, summary: str) -> None:
    client().table("discussions").update(
        {"status": "closed", "summary": summary, "closed_at": _now()}
    ).eq("id", discussion_id).execute()


def messages_since(chat_id: str, since: str, limit: int = DISCUSSION_MESSAGE_LIMIT) -> list[dict]:
    """Up to ``limit`` latest messages of one chat from ``since`` on, oldest first."""
    res = (
        client()
        .table("chat_history")
        .select("sender_name, message_text, is_private")
        .eq("chat_id", chat_id)
        .gte("created_at", since)
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return list(reversed(res.data))
