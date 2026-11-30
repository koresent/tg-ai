import asyncio
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from aiogram import BaseMiddleware, Bot, Dispatcher
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import (
    ChosenInlineResult,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Message,
    TelegramObject,
    Update,
    User,
)
from openai import AsyncOpenAI, OpenAIError

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
EDIT_THROTTLE_SECONDS = 1.5
PLACEHOLDER_TEXT = "⏳ Generating..."
DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_INLINE_MODEL = "google/gemini-3.8-flash"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    bot_token: str
    allowed_user_ids: frozenset[int]
    llm_base_url: str
    llm_api_key: str
    inline_model: str
    system_prompt: str


def parse_allowed_user_ids(raw: str | None) -> frozenset[int]:
    if not raw or not raw.strip():
        raise ValueError("ALLOWED_USER_IDS must be set and contain at least one user ID.")

    ids: set[int] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        try:
            ids.add(int(item))
        except ValueError as exc:
            raise ValueError(f"Invalid user ID in ALLOWED_USER_IDS: {item!r}") from exc

    if not ids:
        raise ValueError("ALLOWED_USER_IDS must contain at least one valid integer user ID.")

    return frozenset(ids)


def load_config() -> Config:
    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if not bot_token:
        raise ValueError("BOT_TOKEN must be set.")

    allowed_user_ids = parse_allowed_user_ids(os.getenv("ALLOWED_USER_IDS"))

    llm_api_key = os.getenv("LLM_API_KEY", "").strip()
    if not llm_api_key:
        raise ValueError("LLM_API_KEY must be set.")

    llm_base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).strip() or DEFAULT_LLM_BASE_URL
    inline_model = os.getenv("INLINE_MODEL", DEFAULT_INLINE_MODEL).strip() or DEFAULT_INLINE_MODEL
    system_prompt = os.getenv("SYSTEM_PROMPT", "").strip()

    return Config(
        bot_token=bot_token,
        allowed_user_ids=allowed_user_ids,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        inline_model=inline_model,
        system_prompt=system_prompt,
    )


def extract_user_id(event: TelegramObject, data: dict[str, Any]) -> int | None:
    event_user = data.get("event_from_user")
    if isinstance(event_user, User):
        return event_user.id

    if isinstance(event, Update):
        if event.inline_query and event.inline_query.from_user:
            return event.inline_query.from_user.id
        if event.chosen_inline_result and event.chosen_inline_result.from_user:
            return event.chosen_inline_result.from_user.id
        if event.guest_message:
            if event.guest_message.from_user:
                return event.guest_message.from_user.id
            if event.guest_message.guest_bot_caller_user:
                return event.guest_message.guest_bot_caller_user.id

    return None


class AllowedUsersMiddleware(BaseMiddleware):
    def __init__(self, allowed_user_ids: frozenset[int]) -> None:
        self.allowed_user_ids = allowed_user_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user_id = extract_user_id(event, data)
        if user_id is None or user_id not in self.allowed_user_ids:
            logger.debug("Dropped update from unauthorized user: %s", user_id)
            return None
        return await handler(event, data)


def truncate_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def extract_guest_prompt(message: Message, bot_username: str | None) -> str:
    raw_text = (message.text or message.caption or "").strip()
    if bot_username:
        pattern = re.compile(rf"@{re.escape(bot_username)}\b", re.IGNORECASE)
        raw_text = pattern.sub("", raw_text).strip()

    reply = message.reply_to_message
    reply_text = (reply.text or reply.caption or "").strip() if reply else ""

    if reply_text and raw_text:
        return f"Context:\n{reply_text}\n\nRequest:\n{raw_text}"
    return raw_text or reply_text


async def safe_edit_inline_message(
    bot: Bot,
    inline_message_id: str,
    text: str,
) -> None:
    bounded = truncate_telegram_text(text)
    for attempt in range(2):
        try:
            await bot.edit_message_text(
                inline_message_id=inline_message_id,
                text=bounded,
                reply_markup=None,
            )
            return
        except TelegramRetryAfter as exc:
            if attempt == 1:
                logger.warning("Rate limited editing inline message %s: %s", inline_message_id, exc)
                return
            await asyncio.sleep(exc.retry_after)
        except TelegramBadRequest as exc:
            if "message is not modified" not in str(exc).lower():
                logger.warning("Failed to edit inline message %s: %s", inline_message_id, exc)
            return


async def stream_to_inline_message(
    bot: Bot,
    client: AsyncOpenAI,
    config: Config,
    inline_message_id: str,
    prompt: str,
) -> None:
    accumulated: list[str] = []
    last_edit_at = 0.0
    last_sent_text = ""

    messages: list[dict[str, str]] = []
    if config.system_prompt:
        messages.append({"role": "system", "content": config.system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        stream = await client.chat.completions.create(
            model=config.inline_model,
            messages=messages,
            stream=True,
        )

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if not delta:
                continue

            accumulated.append(delta)
            current_text = "".join(accumulated)

            now = time.monotonic()
            if current_text.strip() and now - last_edit_at >= EDIT_THROTTLE_SECONDS:
                bounded = truncate_telegram_text(current_text)
                if bounded != last_sent_text:
                    await safe_edit_inline_message(bot, inline_message_id, bounded)
                    last_sent_text = bounded
                    last_edit_at = time.monotonic()

            if len(current_text) >= TELEGRAM_MAX_MESSAGE_LENGTH:
                break

        final_text = "".join(accumulated).strip() or "Empty response from LLM."
        final_bounded = truncate_telegram_text(final_text)
        if final_bounded != last_sent_text:
            await safe_edit_inline_message(bot, inline_message_id, final_bounded)
    except OpenAIError:
        logger.exception("LLM API error while handling inline message %s", inline_message_id)
        await safe_edit_inline_message(bot, inline_message_id, "Error: LLM API request failed.")
    except Exception:
        logger.exception("Unexpected error while handling inline message %s", inline_message_id)
        await safe_edit_inline_message(bot, inline_message_id, "Error: failed to generate response.")


def build_dispatcher(config: Config, client: AsyncOpenAI, bot_username: str | None) -> Dispatcher:
    dp = Dispatcher()
    dp.update.outer_middleware(AllowedUsersMiddleware(config.allowed_user_ids))

    @dp.inline_query()
    async def handle_inline_query(query: InlineQuery) -> None:
        prompt = query.query.strip()
        if not prompt:
            await query.answer(results=[], cache_time=0, is_personal=True)
            return

        # Temporary reply_markup is required so Telegram returns inline_message_id in chosen_inline_result.
        temp_markup = InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text=PLACEHOLDER_TEXT, callback_data="noop")]]
        )
        article = InlineQueryResultArticle(
            id=uuid4().hex,
            title="Ask AI",
            description=truncate_telegram_text(prompt, limit=120),
            input_message_content=InputTextMessageContent(message_text=PLACEHOLDER_TEXT),
            reply_markup=temp_markup,
        )
        await query.answer(results=[article], cache_time=0, is_personal=True)

    @dp.chosen_inline_result()
    async def handle_chosen_inline_result(chosen: ChosenInlineResult, bot: Bot) -> None:
        prompt = chosen.query.strip()
        if not prompt or not chosen.inline_message_id:
            return
        await stream_to_inline_message(bot, client, config, chosen.inline_message_id, prompt)

    @dp.guest_message()
    async def handle_guest_message(message: Message, bot: Bot) -> None:
        if not message.guest_query_id:
            return
        prompt = extract_guest_prompt(message, bot_username)
        if not prompt:
            return

        sent = await message.answer_guest_query(
            result=InlineQueryResultArticle(
                id=uuid4().hex,
                title="AI Response",
                input_message_content=InputTextMessageContent(message_text=PLACEHOLDER_TEXT),
            )
        )
        if sent.inline_message_id:
            await stream_to_inline_message(bot, client, config, sent.inline_message_id, prompt)

    return dp


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config()
    bot = Bot(token=config.bot_token)
    client = AsyncOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
    )

    try:
        me = await bot.get_me()
        dp = build_dispatcher(config, client, me.username)
        logger.info("Starting bot @%s (allowed users: %d)", me.username, len(config.allowed_user_ids))
        await dp.start_polling(
            bot,
            allowed_updates=["inline_query", "chosen_inline_result", "guest_message"],
        )
    finally:
        await client.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
