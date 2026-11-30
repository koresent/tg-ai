import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import bot as tg_bot
import pytest
from aiogram.types import Chat, Message, Update, User
from openai import OpenAIError


def make_user(user_id: int) -> User:
    return User(id=user_id, is_bot=False, first_name="Test")


def make_message(
    user_id: int,
    text: str,
    reply_text: str | None = None,
    guest_query_id: str | None = None,
) -> Message:
    chat = Chat(id=100, type="supergroup", title="Test")
    reply = None
    if reply_text is not None:
        reply = Message(
            message_id=1,
            date=datetime.datetime.now(datetime.UTC),
            chat=chat,
            from_user=make_user(user_id),
            text=reply_text,
        )
    return Message(
        message_id=2,
        date=datetime.datetime.now(datetime.UTC),
        chat=chat,
        from_user=make_user(user_id),
        text=text,
        reply_to_message=reply,
        guest_query_id=guest_query_id,
    )


def test_parse_allowed_user_ids_valid() -> None:
    assert tg_bot.parse_allowed_user_ids("123, 456 ,789") == frozenset({123, 456, 789})


@pytest.mark.parametrize("raw", [None, "", "   ", " , ", "abc", "123,nope"])
def test_parse_allowed_user_ids_invalid(raw: str | None) -> None:
    with pytest.raises(ValueError):
        tg_bot.parse_allowed_user_ids(raw)


def test_load_config_requires_allowed_users(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_TOKEN", "123:abc")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.delenv("ALLOWED_USER_IDS", raising=False)
    with pytest.raises(ValueError, match="ALLOWED_USER_IDS"):
        tg_bot.load_config()


def test_truncate_telegram_text() -> None:
    short = "hello"
    assert tg_bot.truncate_telegram_text(short) == "hello"

    long_text = "a" * 5000
    truncated = tg_bot.truncate_telegram_text(long_text)
    assert len(truncated) == 4096
    assert truncated.endswith("...")


def test_extract_guest_prompt() -> None:
    msg = make_message(1, "@my_ai_bot explain this", reply_text="some code")
    assert tg_bot.extract_guest_prompt(msg, "my_ai_bot") == (
        "Context:\nsome code\n\nRequest:\nexplain this"
    )

    msg_only_mention = make_message(1, "@my_ai_bot", reply_text="summarize me")
    assert tg_bot.extract_guest_prompt(msg_only_mention, "my_ai_bot") == "summarize me"

    msg_direct = make_message(1, "@MY_AI_BOT what is 2+2?")
    assert tg_bot.extract_guest_prompt(msg_direct, "my_ai_bot") == "what is 2+2?"


def test_allowed_users_middleware_blocks_and_allows() -> None:
    async def run() -> None:
        middleware = tg_bot.AllowedUsersMiddleware(frozenset({42}))
        handler = AsyncMock(return_value="ok")

        allowed_update = Update(
            update_id=1,
            guest_message=make_message(42, "@bot hi", guest_query_id="gq1"),
        )
        res_allowed = await middleware(handler, allowed_update, {})
        assert res_allowed == "ok"
        handler.assert_awaited_once()

        handler.reset_mock()
        blocked_update = Update(
            update_id=2,
            guest_message=make_message(99, "@bot hi", guest_query_id="gq2"),
        )
        res_blocked = await middleware(handler, blocked_update, {})
        assert res_blocked is None
        handler.assert_not_awaited()

    asyncio.run(run())


def test_stream_to_inline_message_success() -> None:
    async def run() -> None:
        async def fake_stream():
            for part in ("Hello", ", ", "world!"):
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=part))]
                )

        bot = AsyncMock()
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=fake_stream()))
            )
        )
        config = tg_bot.Config(
            bot_token="123:abc",
            allowed_user_ids=frozenset({1}),
            llm_base_url=tg_bot.DEFAULT_LLM_BASE_URL,
            llm_api_key="sk-test",
            inline_model="test-model",
            system_prompt="sys",
        )

        await tg_bot.stream_to_inline_message(bot, client, config, "inline-1", "hi")
        bot.edit_message_text.assert_awaited()
        last_call = bot.edit_message_text.await_args_list[-1].kwargs
        assert last_call["inline_message_id"] == "inline-1"
        assert last_call["text"] == "Hello, world!"
        assert last_call["reply_markup"] is None

    asyncio.run(run())


def test_stream_to_inline_message_api_error() -> None:
    async def run() -> None:
        bot = AsyncMock()
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(side_effect=OpenAIError("boom")))
            )
        )
        config = tg_bot.Config(
            bot_token="123:abc",
            allowed_user_ids=frozenset({1}),
            llm_base_url=tg_bot.DEFAULT_LLM_BASE_URL,
            llm_api_key="sk-test",
            inline_model="test-model",
            system_prompt="sys",
        )

        await tg_bot.stream_to_inline_message(bot, client, config, "inline-2", "hi")
        last_call = bot.edit_message_text.await_args_list[-1].kwargs
        assert last_call["text"] == "Error: LLM API request failed."
        assert last_call["reply_markup"] is None

    asyncio.run(run())
