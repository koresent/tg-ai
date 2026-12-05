import asyncio
import html
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from aiogram import BaseMiddleware, Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.types import (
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
INLINE_WAIT_SECONDS = 12.0
INLINE_CACHE_TTL_SECONDS = 120.0
INLINE_TRIGGER_SUFFIX = "0"
DEFAULT_PLACEHOLDER_TEXT = "..."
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
    placeholder_text: str = DEFAULT_PLACEHOLDER_TEXT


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
    placeholder_text = os.getenv("PLACEHOLDER_TEXT", DEFAULT_PLACEHOLDER_TEXT).strip() or DEFAULT_PLACEHOLDER_TEXT

    return Config(
        bot_token=bot_token,
        allowed_user_ids=allowed_user_ids,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        inline_model=inline_model,
        system_prompt=system_prompt,
        placeholder_text=placeholder_text,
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


_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"(?:^&gt;\s?(.*)$\n?)+", re.MULTILINE)
_BOLD_ASTERISK_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__", re.DOTALL)
_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_ITALIC_ASTERISK_RE = re.compile(r"(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)")
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\n]+?)_(?!\w)")


def _format_markdown_segment(segment: str) -> str:
    escaped = html.escape(segment, quote=False)

    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        url = match.group(2).replace('"', "%22")
        return f'<a href="{url}">{label}</a>'

    def _replace_blockquote(match: re.Match[str]) -> str:
        lines = [re.sub(r"^&gt;\s?", "", line) for line in match.group(0).rstrip("\n").splitlines()]
        suffix = "\n" if match.group(0).endswith("\n") else ""
        return f"<blockquote>{'\n'.join(lines)}</blockquote>{suffix}"

    escaped = _BLOCKQUOTE_RE.sub(_replace_blockquote, escaped)
    escaped = _HEADING_RE.sub(r"<b>\1</b>", escaped)
    escaped = _LINK_RE.sub(_replace_link, escaped)
    escaped = _BOLD_ASTERISK_RE.sub(r"<b>\1</b>", escaped)
    escaped = _BOLD_UNDERSCORE_RE.sub(r"<b>\1</b>", escaped)
    escaped = _STRIKE_RE.sub(r"<s>\1</s>", escaped)
    escaped = _ITALIC_ASTERISK_RE.sub(r"<i>\1</i>", escaped)
    escaped = _ITALIC_UNDERSCORE_RE.sub(r"<i>\1</i>", escaped)
    return escaped


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard LLM Markdown into Telegram-compatible HTML."""
    placeholders: list[str] = []

    def _store(value: str) -> str:
        token = f"\x00PH{len(placeholders)}\x00"
        placeholders.append(value)
        return token

    def _replace_fenced(match: re.Match[str]) -> str:
        lang = html.escape(match.group(1).strip(), quote=True)
        code = html.escape(match.group(2).strip("\n"), quote=False)
        if lang:
            return _store(f'<pre><code class="language-{lang}">{code}</code></pre>')
        return _store(f"<pre>{code}</pre>")

    def _replace_inline_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1), quote=False)
        return _store(f"<code>{code}</code>")

    with_code = _FENCED_CODE_RE.sub(_replace_fenced, text)
    with_code = _INLINE_CODE_RE.sub(_replace_inline_code, with_code)

    formatted = _format_markdown_segment(with_code)
    for idx, value in enumerate(placeholders):
        formatted = formatted.replace(f"\x00PH{idx}\x00", value)
    return formatted


def render_bounded_telegram_html(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> str | None:
    """Render Markdown to Telegram HTML within the character limit, or None if it cannot fit."""
    rendered = markdown_to_telegram_html(text)
    if len(rendered) <= limit:
        return rendered

    low, high = 0, len(text)
    best: str | None = None
    while low <= high:
        mid = (low + high) // 2
        candidate = markdown_to_telegram_html(truncate_telegram_text(text, limit=mid))
        if len(candidate) <= limit:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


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


async def _edit_inline_once(
    bot: Bot,
    inline_message_id: str,
    text: str,
    parse_mode: ParseMode | None = None,
) -> bool:
    """Attempt an inline message edit; return True if handled (success or non-parse error)."""
    kwargs: dict[str, Any] = {
        "inline_message_id": inline_message_id,
        "text": text,
        "reply_markup": None,
    }
    if parse_mode is not None:
        kwargs["parse_mode"] = parse_mode

    for attempt in range(2):
        try:
            await bot.edit_message_text(**kwargs)
            return True
        except TelegramRetryAfter as exc:
            if attempt == 1:
                logger.warning("Rate limited editing inline message %s: %s", inline_message_id, exc)
                return True
            await asyncio.sleep(exc.retry_after)
        except TelegramBadRequest as exc:
            msg = str(exc).lower()
            if "message is not modified" in msg:
                return True
            if parse_mode is not None and "can't parse entities" in msg:
                logger.debug("Falling back to plain text for inline message %s: %s", inline_message_id, exc)
                return False
            logger.warning("Failed to edit inline message %s: %s", inline_message_id, exc)
            return True
    return True


async def safe_edit_inline_message(
    bot: Bot,
    inline_message_id: str,
    text: str,
) -> None:
    html_text = render_bounded_telegram_html(text)
    if html_text is not None:
        if await _edit_inline_once(bot, inline_message_id, html_text, parse_mode=ParseMode.HTML):
            return

    await _edit_inline_once(bot, inline_message_id, truncate_telegram_text(text))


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
        await safe_edit_inline_message(bot, inline_message_id, "Request failed")
    except Exception:
        logger.exception("Unexpected error while handling inline message %s", inline_message_id)
        await safe_edit_inline_message(bot, inline_message_id, "Request failed")


async def generate_llm_response(
    client: AsyncOpenAI,
    config: Config,
    prompt: str,
) -> str:
    """Generate a complete non-streaming response from the configured LLM."""
    messages: list[dict[str, str]] = []
    if config.system_prompt:
        messages.append({"role": "system", "content": config.system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = await client.chat.completions.create(
            model=config.inline_model,
            messages=messages,
            stream=False,
        )
        content = response.choices[0].message.content if response.choices else ""
        return (content or "").strip() or "Empty response from LLM."
    except OpenAIError:
        logger.exception("LLM API error while handling inline prompt")
        return "Error: LLM API request failed."
    except Exception:
        logger.exception("Unexpected error while handling inline prompt")
        return "Error: failed to generate response."


def extract_triggered_inline_prompt(raw_query: str, suffix: str = INLINE_TRIGGER_SUFFIX) -> str | None:
    """Return the cleaned prompt if raw_query ends with the trigger suffix, else None."""
    stripped = raw_query.rstrip()
    if not stripped.endswith(suffix):
        return None
    prompt = stripped[: -len(suffix)].strip()
    return prompt or None


def build_inline_article(response_text: str) -> InlineQueryResultArticle:
    """Build an inline article with HTML formatting (if valid) and no reply_markup."""
    html_text = render_bounded_telegram_html(response_text)
    if html_text is not None:
        content = InputTextMessageContent(
            message_text=html_text,
            parse_mode=ParseMode.HTML,
        )
    else:
        content = InputTextMessageContent(
            message_text=truncate_telegram_text(response_text),
        )

    return InlineQueryResultArticle(
        id=uuid4().hex,
        title="Response",
        description=truncate_telegram_text(response_text, limit=120),
        input_message_content=content,
    )


@dataclass
class _CachedGeneration:
    task: asyncio.Task[str]
    created_at: float


def build_dispatcher(config: Config, client: AsyncOpenAI, bot_username: str | None) -> Dispatcher:
    dp = Dispatcher()
    dp.update.outer_middleware(AllowedUsersMiddleware(config.allowed_user_ids))
    inline_cache: dict[tuple[int, str], _CachedGeneration] = {}

    def _prune_inline_cache(now: float) -> None:
        expired = [
            key
            for key, entry in inline_cache.items()
            if entry.task.done() and (now - entry.created_at) > INLINE_CACHE_TTL_SECONDS
        ]
        for key in expired:
            inline_cache.pop(key, None)

    @dp.inline_query()
    async def handle_inline_query(query: InlineQuery) -> None:
        prompt = extract_triggered_inline_prompt(query.query)
        if not prompt:
            await query.answer(results=[], cache_time=0, is_personal=True)
            return

        now = time.monotonic()
        _prune_inline_cache(now)
        cache_key = (query.from_user.id, prompt)
        entry = inline_cache.get(cache_key)
        if entry is None or (entry.task.done() and (now - entry.created_at) > INLINE_CACHE_TTL_SECONDS):
            entry = _CachedGeneration(
                task=asyncio.create_task(generate_llm_response(client, config, prompt)),
                created_at=now,
            )
            inline_cache[cache_key] = entry

        try:
            response_text = await asyncio.wait_for(asyncio.shield(entry.task), timeout=INLINE_WAIT_SECONDS)
        except TimeoutError:
            logger.info("Inline generation exceeded %.1fs for user %s; continuing in background", INLINE_WAIT_SECONDS, query.from_user.id)
            return

        article = build_inline_article(response_text)
        try:
            await query.answer(results=[article], cache_time=0, is_personal=True)
        except TelegramBadRequest as exc:
            if "can't parse entities" in str(exc).lower():
                fallback = InlineQueryResultArticle(
                    id=uuid4().hex,
                    title="Response",
                    description=truncate_telegram_text(response_text, limit=120),
                    input_message_content=InputTextMessageContent(
                        message_text=truncate_telegram_text(response_text),
                    ),
                )
                await query.answer(results=[fallback], cache_time=0, is_personal=True)
                return
            logger.warning("Failed to answer inline query %s: %s", query.id, exc)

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
                title="Response",
                input_message_content=InputTextMessageContent(message_text=config.placeholder_text),
            )
        )
        if sent.inline_message_id:
            await stream_to_inline_message(bot, client, config, sent.inline_message_id, prompt)

    return dp


def build_bot_session() -> AiohttpSession:
    # Disable keep-alive reuse so long-polling does not hang on stale proxy/NAT connections.
    session = AiohttpSession(timeout=20.0)
    session._connector_init["force_close"] = True
    return session


async def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config()
    bot = Bot(token=config.bot_token, session=build_bot_session())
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
            allowed_updates=["inline_query", "guest_message"],
        )
    finally:
        await client.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
