import logging

from fastapi import FastAPI

from .platforms import github, telegram

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Bobby")
app.include_router(telegram.router)
app.include_router(github.router)


@app.get("/")
async def health_check():
    return {"status": "ok"}
