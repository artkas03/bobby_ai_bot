import asyncio
import hashlib
import hmac
import json

from fastapi import APIRouter, Header, HTTPException, Request

from .. import storage
from ..config import settings

router = APIRouter()

SUMMARY_LENGTH = 300


def verify_signature(body: bytes, signature: str | None) -> bool:
    secret = settings.github_webhook_secret
    if not secret or not signature:
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


@router.post("/github-webhook")
async def webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str | None = Header(default=None),
):
    body = await request.body()
    if not verify_signature(body, x_hub_signature_256):
        raise HTTPException(status_code=403)
    if x_github_event != "pull_request":
        return {"ok": True}

    payload = json.loads(body)
    pr = payload["pull_request"]
    status = "merged" if pr.get("merged") else pr["state"]  # open / closed / merged
    await asyncio.to_thread(
        storage.upsert_pr,
        payload["repository"]["full_name"],
        pr["number"],
        pr["user"]["login"],
        pr["title"],
        (pr.get("body") or "").strip()[:SUMMARY_LENGTH],
        status,
    )
    return {"ok": True}
