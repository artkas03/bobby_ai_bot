import os
import sys

os.environ.setdefault("TELEGRAM_WEBHOOK_SECRET", "tg-secret")
os.environ.setdefault("GITHUB_WEBHOOK_SECRET", "gh-secret")
os.environ.setdefault("BOT_USERNAME", "@Bobby_Bot")
os.environ.setdefault("ALLOWED_USERS", "1,2")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
