# TG AI

A minimal async Telegram AI bot for Inline Mode (`@bot <query>`) and Guest Chat Mode (Bot API 10.0+), powered by `aiogram` and `AsyncOpenAI` (OpenRouter by default).

- **Two-phase Inline Mode**: `inline_query` returns a placeholder without calling the LLM; `chosen_inline_result` streams the response via `edit_message_text` with 1.5s throttling.
- **Guest Chat Mode**: handles `@bot` mentions in any chat without joining, streaming the reply into `answer_guest_query`.
- **Allowlist**: drops all updates from users outside `ALLOWED_USER_IDS` at `dp.update.outer_middleware`.

## BotFather

Enable `/setinline`, `/setinlinefeedback` (`100%`), and optionally **Guest Mode** in `@BotFather`.

## Deployment

```bash
cp .env.example .env
docker compose up -d
```
