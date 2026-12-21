import logging

from fastapi import FastAPI

from .platforms import github, telegram

logging.basicConfig(level=logging.INFO)
# httpx logs every request URL at INFO, and Telegram URLs contain the bot token.
for noisy in ("httpx", "httpcore", "LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

app = FastAPI(title="Bobby")
app.include_router(telegram.router)
app.include_router(github.router)


@app.get("/")
async def health_check():
    return {"status": "ok"}
