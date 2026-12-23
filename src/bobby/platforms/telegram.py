import asyncio
import hmac
import logging

import httpx
from fastapi import APIRouter, Header, HTTPException, Request

from .. import storage
from ..config import settings
from ..core import Attachment, IncomingMessage, handle_message
from .telegram_format import markdown_to_html, split_message

log = logging.getLogger(__name__)
router = APIRouter()

MAX_MESSAGE_LENGTH = 4096
# Leaves room for the HTML tags added when formatting each chunk.
CHUNK_LENGTH = 3500
PROCESSING_TEXT = "⏳ Processing request..."
# The Bot API refuses downloads over 20 MB.
MAX_FILE_SIZE = 20 * 1024 * 1024
# Retries for network errors when talking to the Bot API.
API_ATTEMPTS = 3
# Album items arrive as separate updates; give the others a moment to be recorded.
MEDIA_GROUP_WAIT_SECONDS = 1.5


async def request_with_retry(method: str, url: str, timeout: float, **kwargs) -> httpx.Response:
    """HTTP request to Telegram, retried on network errors such as failed TLS handshakes."""
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(1, API_ATTEMPTS + 1):
            try:
                return await client.request(method, url, **kwargs)
            except httpx.TransportError:
                if attempt == API_ATTEMPTS:
                    raise
                await asyncio.sleep(0.5 * attempt)


async def call_api(method: str, data: dict) -> dict:
    url = f"https://api.telegram.org/bot{settings.telegram_token}/{method}"
    res = await request_with_retry("POST", url, timeout=15, json=data)
    body = res.json()
    if not body.get("ok"):
        log.warning("Telegram %s failed: %s", method, body.get("description"))
    return body


async def download_file(file_id: str) -> bytes:
    info = await call_api("getFile", {"file_id": file_id})
    path = info["result"]["file_path"]
    url = f"https://api.telegram.org/file/bot{settings.telegram_token}/{path}"
    res = await request_with_retry("GET", url, timeout=30)
    res.raise_for_status()
    return res.content


async def send_text(chat_id: str, text: str) -> int | None:
    """Send formatted text, falling back to plain text if Telegram rejects the HTML.

    Returns the id of the last message sent.
    """
    message_id = None
    for chunk in split_message(text, CHUNK_LENGTH):
        body = await call_api("sendMessage", {
            "chat_id": chat_id, "text": markdown_to_html(chunk), "parse_mode": "HTML",
        })
        if not body.get("ok"):
            body = await call_api("sendMessage", {"chat_id": chat_id, "text": chunk[:MAX_MESSAGE_LENGTH]})
        message_id = (body.get("result") or {}).get("message_id")
    return message_id


async def send_document(chat_id: str, name: str, data: bytes) -> None:
    url = f"https://api.telegram.org/bot{settings.telegram_token}/sendDocument"
    res = await request_with_retry("POST", url, timeout=60, data={"chat_id": chat_id},
                                   files={"document": (name, data)})
    body = res.json()
    if not body.get("ok"):
        log.warning("Telegram sendDocument failed: %s", body.get("description"))


async def delete_message(chat_id: str, message_id: int | None) -> None:
    if message_id is not None:
        await call_api("deleteMessage", {"chat_id": chat_id, "message_id": message_id})


def extract_files(message: dict) -> list[dict]:
    """File references (not content) attached to a Telegram message."""
    files = []
    if doc := message.get("document"):
        files.append({
            "file_id": doc["file_id"],
            "file_name": doc.get("file_name") or "document",
            "mime_type": doc.get("mime_type") or "application/octet-stream",
            "file_size": doc.get("file_size") or 0,
        })
    if photos := message.get("photo"):
        largest = photos[-1]
        files.append({
            "file_id": largest["file_id"],
            "file_name": "photo.jpg",
            "mime_type": "image/jpeg",
            "file_size": largest.get("file_size") or 0,
        })
    return files


async def collect_files(message: dict) -> list[dict]:
    """Files of this message, its album, the replied-to message and that message's album."""
    chat_id = str(message["chat"]["id"])
    found = []
    sources = [message]
    if replied := message.get("reply_to_message"):
        sources.append(replied)
    for source in sources:
        author = sender_name(source.get("from") or {})
        files = extract_files(source)
        if group_id := source.get("media_group_id"):
            if source is message:
                await asyncio.sleep(MEDIA_GROUP_WAIT_SECONDS)
            files += await asyncio.to_thread(storage.media_group_files, chat_id, group_id)
        found += [{**f, "shared_by": author} for f in files]
    unique = {f["file_id"]: f for f in found}
    return list(unique.values())


def sender_name(user: dict) -> str:
    return user.get("first_name") or user.get("username") or "Dev"


def make_loader(message: dict):
    async def load() -> list[Attachment]:
        attachments = []
        for f in await collect_files(message):
            if f["file_size"] > MAX_FILE_SIZE:
                log.info("Skipping %s: too large", f["file_name"])
                continue
            try:
                data = await download_file(f["file_id"])
            except Exception:
                # One broken download shouldn't cost the whole answer; the model is told it's missing.
                log.warning("Could not download %s", f["file_name"], exc_info=True)
                data = None
            attachments.append(Attachment(f["file_name"], f["mime_type"], data, f["shared_by"]))
        return attachments

    return load


def make_progress_notifier(chat_id: str):
    """Shows a placeholder once; ``clear`` deletes it before the real answer is sent."""
    state: dict[str, int | None] = {"message_id": None}

    # Both are best-effort: a failed placeholder must not stop the real answer.
    async def notify() -> None:
        if state["message_id"] is None:
            state["message_id"] = 0
            try:
                body = await call_api("sendMessage", {"chat_id": chat_id, "text": PROCESSING_TEXT})
                state["message_id"] = (body.get("result") or {}).get("message_id") or 0
            except Exception:
                log.warning("Could not send the progress message", exc_info=True)

    async def clear() -> None:
        try:
            await delete_message(chat_id, state["message_id"] or None)
        except Exception:
            log.warning("Could not delete the progress message", exc_info=True)
        state["message_id"] = None

    return notify, clear


def to_incoming(message: dict) -> IncomingMessage | None:
    text = (message.get("text") or message.get("caption") or "").strip()
    files = extract_files(message)
    if not text and not files:
        return None  # stickers, voice, service messages
    return IncomingMessage(
        chat_id=str(message["chat"]["id"]),
        sender=sender_name(message["from"]),
        text=text,
        is_private=message["chat"]["type"] == "private",
        mentions_bot=_mentions_bot(message, text),
        file_names=[f["file_name"] for f in files],
        reply_context=reply_context(message),
        load_attachments=make_loader(message),
    )


def reply_context(message: dict) -> str:
    replied = message.get("reply_to_message")
    if not replied:
        return ""
    author = sender_name(replied.get("from") or {})
    text = (replied.get("text") or replied.get("caption") or "").strip()
    names = [f["file_name"] for f in extract_files(replied)]
    if names:
        text = f"{text} [files: {', '.join(names)}]".strip()
    return f"{author}: {text or '[no text]'}"


def _mentions_bot(message: dict, text: str) -> bool:
    """True if the message tags the bot or replies to one of its messages."""
    name = settings.bot_username
    if not name:
        return False
    replied_to = (message.get("reply_to_message") or {}).get("from") or {}
    return f"@{name}" in text.lower() or (replied_to.get("username") or "").lower() == name


@router.post("/tg-webhook")
async def webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
):
    # Telegram sends this header when the webhook is registered with secret_token.
    expected = settings.telegram_webhook_secret
    if not expected or not hmac.compare_digest(x_telegram_bot_api_secret_token or "", expected):
        raise HTTPException(status_code=403)

    update = await request.json()
    message = update.get("message")
    if not message or "from" not in message:
        return {"ok": True}
    if message["from"]["id"] not in settings.allowed_users:
        return {"ok": True}

    incoming = to_incoming(message)
    if incoming is None:
        return {"ok": True}
    incoming.notify_processing, clear_progress = make_progress_notifier(incoming.chat_id)

    try:
        if files := extract_files(message):
            await asyncio.to_thread(
                storage.save_files, incoming.chat_id, message["message_id"],
                message.get("media_group_id"), files,
            )
        reply = await handle_message(incoming)
    except Exception:
        # Returning 200 stops Telegram from retrying the same update forever.
        log.exception("Failed to handle Telegram update %s", update.get("update_id"))
        await clear_progress()
        await send_text(incoming.chat_id, "⚠️ Something went wrong. Check the logs.")
        return {"ok": True}

    await clear_progress()
    if reply:
        if reply.delete_original:
            await call_api("deleteMessage", {"chat_id": incoming.chat_id, "message_id": message["message_id"]})
        await send_text(incoming.chat_id, reply.text)
        for generated in reply.files:
            await send_document(incoming.chat_id, generated.name, generated.data)
    return {"ok": True}
