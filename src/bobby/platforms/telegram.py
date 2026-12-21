import hmac
import logging

import httpx
from fastapi import APIRouter, Header, HTTPException, Request

from ..config import settings
from ..core import IncomingMessage, handle_message

log = logging.getLogger(__name__)
router = APIRouter()

MAX_MESSAGE_LENGTH = 4096


async def call_api(method: str, data: dict) -> dict:
    url = f"https://api.telegram.org/bot{settings.telegram_token}/{method}"
    async with httpx.AsyncClient(timeout=15) as client:
        res = await client.post(url, json=data)
    body = res.json()
    if not body.get("ok"):
        log.warning("Telegram %s failed: %s", method, body.get("description"))
    return body


async def send_text(chat_id: str, text: str) -> None:
    for start in range(0, len(text), MAX_MESSAGE_LENGTH):
        await call_api("sendMessage", {"chat_id": chat_id, "text": text[start:start + MAX_MESSAGE_LENGTH]})


def to_incoming(message: dict) -> IncomingMessage | None:
    text = (message.get("text") or "").strip()
    if not text:
        return None  # stickers, photos, service messages
    sender = message["from"]
    return IncomingMessage(
        chat_id=str(message["chat"]["id"]),
        sender=sender.get("first_name") or sender.get("username") or "Dev",
        text=text,
        is_private=message["chat"]["type"] == "private",
        mentions_bot=_mentions_bot(message, text),
    )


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
