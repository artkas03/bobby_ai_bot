import asyncio
import hmac
import logging

import httpx
from fastapi import APIRouter, Header, HTTPException, Request

from .. import storage
from ..config import settings
from ..core import Attachment, IncomingMessage, handle_message

log = logging.getLogger(__name__)
router = APIRouter()

MAX_MESSAGE_LENGTH = 4096
# The Bot API refuses downloads over 20 MB.
MAX_FILE_SIZE = 20 * 1024 * 1024
# Album items arrive as separate updates; give the others a moment to be recorded.
MEDIA_GROUP_WAIT_SECONDS = 1.5


async def call_api(method: str, data: dict) -> dict:
    url = f"https://api.telegram.org/bot{settings.telegram_token}/{method}"
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.post(url, json=data)
    body = res.json()
    if not body.get("ok"):
        log.warning("Telegram %s failed: %s", method, body.get("description"))
    return body


async def download_file(file_id: str) -> bytes:
    info = await call_api("getFile", {"file_id": file_id})
    path = info["result"]["file_path"]
    url = f"https://api.telegram.org/file/bot{settings.telegram_token}/{path}"
    async with httpx.AsyncClient(timeout=30) as client:
        res = await client.get(url)
    res.raise_for_status()
    return res.content


async def send_text(chat_id: str, text: str) -> None:
    for start in range(0, len(text), MAX_MESSAGE_LENGTH):
        await call_api("sendMessage", {"chat_id": chat_id, "text": text[start:start + MAX_MESSAGE_LENGTH]})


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
        found += extract_files(source)
        if group_id := source.get("media_group_id"):
            if source is message:
                await asyncio.sleep(MEDIA_GROUP_WAIT_SECONDS)
            found += await asyncio.to_thread(storage.media_group_files, chat_id, group_id)
    unique = {f["file_id"]: f for f in found}
    return list(unique.values())


def make_loader(message: dict):
    async def load() -> list[Attachment]:
        attachments = []
        for f in await collect_files(message):
            if f["file_size"] > MAX_FILE_SIZE:
                log.info("Skipping %s: too large", f["file_name"])
                continue
            data = await download_file(f["file_id"])
            attachments.append(Attachment(f["file_name"], f["mime_type"], data))
        return attachments

    return load


def to_incoming(message: dict) -> IncomingMessage | None:
    text = (message.get("text") or message.get("caption") or "").strip()
    files = extract_files(message)
    if not text and not files:
        return None  # stickers, voice, service messages
    sender = message["from"]
    return IncomingMessage(
        chat_id=str(message["chat"]["id"]),
        sender=sender.get("first_name") or sender.get("username") or "Dev",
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
    author = (replied.get("from") or {}).get("first_name") or "someone"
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
        await send_text(incoming.chat_id, "⚠️ Something went wrong. Check the logs.")
        return {"ok": True}

    if reply:
        if reply.delete_original:
            await call_api("deleteMessage", {"chat_id": incoming.chat_id, "message_id": message["message_id"]})
        await send_text(incoming.chat_id, reply.text)
    return {"ok": True}
