import os
from dataclasses import dataclass, field


def _int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


@dataclass(frozen=True)
class Settings:
    supabase_url: str = field(default_factory=lambda: os.environ.get("SUPABASE_URL", ""))
    supabase_key: str = field(default_factory=lambda: os.environ.get("SUPABASE_KEY", ""))
    embedding_key: str = field(default_factory=lambda: os.environ.get("EMBEDDING_KEY", ""))

    # Telegram
    telegram_token: str = field(default_factory=lambda: os.environ.get("TELEGRAM_TOKEN", ""))
    telegram_webhook_secret: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_WEBHOOK_SECRET", "")
    )
    bot_username: str = field(
        default_factory=lambda: os.environ.get("BOT_USERNAME", "").lstrip("@").lower()
    )
    # Telegram user ids allowed to talk to the bot. Empty means nobody (fail closed).
    allowed_users: list[int] = field(
        default_factory=lambda: _int_list(os.environ.get("ALLOWED_USERS", ""))
    )

    # Models tried in order when the main one is overloaded. Must use the same API key.
    # Empty means the defaults in llm.py.
    fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip() for m in os.environ.get("FALLBACK_MODELS", "").split(",") if m.strip()
        ]
    )

    # GitHub
    github_webhook_secret: str = field(
        default_factory=lambda: os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    )


settings = Settings()
