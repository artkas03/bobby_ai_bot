# Bobby

A project assistant for a two-person game dev team. Bobby sits in a Telegram chat and keeps
everyone on the same page: it learns from the documents you share, remembers the decisions you
agree on, watches open pull requests, and points out contradictions and obvious mistakes before
they turn into work that has to be redone. It doesn't make decisions for the team; it flags
problems and suggests who should resolve them.

## Features

- **Contradiction checks.** Every answer is grounded in recent chat history, the team's saved
  decisions and the list of open PRs.
- **Project memory.** `/remember <fact>` and agreed decisions are stored with dates. The whole
  memory goes into every answer (with a semantic-search fallback once it grows too large), newer
  entries win over older ones, and the model hides entries a new decision makes outdated. Before
  saving, every fact is compared with existing ones: exact duplicates are skipped, close matches are
  reported with a `/forget` suggestion.
- **Learns from files.** Text files (Markdown, code, configs), images and PDFs attached to a
  message, to its album, or to the message you reply to are passed to the model. Bobby saves the
  key facts from project documents to memory and relies on them in later answers.
- **Discussion mode.** Tag Bobby with a question or a question list ("let's go through these")
  and it opens a discussion on its own, then takes the questions one at a time: offers options,
  challenges weak answers, and flags conflicts with earlier decisions. Tag it again and it judges
  whether you reached a decision: if so, it saves it and moves to the next question; if not, it says
  what is still open. For the current question it sees every message, however many there are, but
  the model is only called when someone tags Bobby or replies to it, which keeps free-tier usage low.
- **Creates files.** Ask for a summary, a table or a document and Bobby sends it as a file: PDF
  (Cyrillic supported) or any text format such as txt, md, csv or json.
- **Remembers its own answers,** so follow-ups make sense.
- **Understands replies.** When you reply to a message, its text and files are part of the context.
- **PR awareness.** A GitHub webhook keeps a table of open, closed and merged pull requests.
- **Swappable LLM.** `/set_key <provider> <key>` switches between Gemini, Claude, OpenAI or any
  [LiteLLM](https://docs.litellm.ai/) model at runtime, with no redeploy.
- **Built for more platforms.** The bot logic is platform-independent; Telegram and GitHub are thin
  adapters, so a Discord adapter can be added without touching the core.

## Architecture

```
Telegram ──webhook──▶ platforms/telegram.py ─┐
                                             ├─▶ core.py ──▶ llm.py (LiteLLM: chat + embeddings)
GitHub ────webhook──▶ platforms/github.py ───┘      │
                                                    └──▶ storage.py (Supabase / Postgres + pgvector)
```

| Path | Purpose |
| --- | --- |
| `src/main.py` | Vercel entry point |
| `src/bobby/app.py` | FastAPI app and routes |
| `src/bobby/core.py` | Commands, prompt building, answering |
| `src/bobby/llm.py` | Model selection, completions, embeddings |
| `src/bobby/storage.py` | Supabase queries |
| `src/bobby/platforms/` | Telegram and GitHub adapters |
| `sql/schema.sql` | Database schema and the `match_memory` search function |

## Commands

| Command | What it does |
| --- | --- |
| `/remember <fact>` | Save a decision to project memory |
| `/remember` with files | Save the key facts from the attached or replied-to files |
| `/set_key <provider> <api_key>` | Switch the LLM. DM only; the message is deleted right away. Providers: `gemini`, `claude`, `openai`, `opensource`, or a full LiteLLM model id |
| `/discuss <topic>` | Start a discussion by hand; attach or reply to a question list to use it |
| `/export [pdf]` | All questions and decisions of the latest discussion as a file, straight from the database |
| `/export memory [pdf]` | The whole project memory as a file |
| `/forget <id> [id...]` | Hide outdated memory entries (Bobby suggests ids when a new fact looks similar) |
| `/question` | Show the current question of the open discussion |
| `/next [decision]` | Close the current question, with your wording of the decision if given |
| `/done [note]` | End the discussion and post a summary |
| `/help` | List commands |

In a DM the bot answers every message. In a group it answers when mentioned (`@your_bot`) or
replied to, and silently records everything else as context. Put the mention in the file caption to
ask about files; a file sent without a caption is only recorded.

> History is shared across chats on purpose: Bobby sees what each developer said in their DMs too,
> because contradictions often appear between two private conversations.

## Setup

1. **Database.** Create a [Supabase](https://supabase.com/) project and run `sql/schema.sql` in the
   SQL editor.
2. **Telegram bot.** Create a bot with [@BotFather](https://t.me/BotFather). To let it read all group
   messages, disable privacy mode (`/setprivacy`). For `/set_key` cleanup in groups it needs admin
   rights to delete messages.
3. **Environment.** Copy `.env.example` to `.env` and fill it in. Find your Telegram user id with
   [@userinfobot](https://t.me/userinfobot).
4. **Deploy** to [Vercel](https://vercel.com/) (`vercel deploy`) and add the same environment
   variables in the project settings.
5. **Register the webhook**, using the same secret as `TELEGRAM_WEBHOOK_SECRET`:
   ```bash
   curl "https://api.telegram.org/bot<TELEGRAM_TOKEN>/setWebhook" \
     -d "url=https://<your-app>.vercel.app/tg-webhook" \
     -d "secret_token=<TELEGRAM_WEBHOOK_SECRET>"
   ```
6. **GitHub (optional).** In the game repo, go to Settings → Webhooks, set the payload URL to
   `https://<your-app>.vercel.app/github-webhook`, the content type to `application/json`, the secret
   to `GITHUB_WEBHOOK_SECRET`, and choose the *Pull requests* event.
7. In a DM with the bot, send `/set_key gemini <your-key>`.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
uvicorn main:app --app-dir src --reload --env-file .env
```

Use a tunnel such as [ngrok](https://ngrok.com/) to point the Telegram webhook at your machine.

## Security notes

- Both webhooks reject requests without a valid secret, so forged updates can't run commands.
- Only users listed in `ALLOWED_USERS` can talk to the bot; an empty list locks it.
- LLM keys are stored in the `bot_config` table. Row level security is enabled, so only the service
  role key can read them.
- Provider error messages are logged, never sent to chat, since they may contain parts of a key.

## Credits

PDFs use the [DejaVu](https://dejavu-fonts.github.io/) fonts, bundled in `src/bobby/fonts` under
their own license (`LICENSE-DejaVu`).
