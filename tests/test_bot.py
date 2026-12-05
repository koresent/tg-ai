import asyncio
import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import bot as tg_bot
import pytest
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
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


def test_load_config_placeholder_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOT_TOKEN", "123:abc")
    monkeypatch.setenv("ALLOWED_USER_IDS", "1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.delenv("PLACEHOLDER_TEXT", raising=False)
    assert tg_bot.load_config().placeholder_text == tg_bot.DEFAULT_PLACEHOLDER_TEXT

    monkeypatch.setenv("PLACEHOLDER_TEXT", "⏳ Поиск...")
    assert tg_bot.load_config().placeholder_text == "⏳ Поиск..."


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
        assert last_call["parse_mode"] == ParseMode.HTML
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
        assert last_call["text"] == "Request failed"
        assert last_call["parse_mode"] == ParseMode.HTML
        assert last_call["reply_markup"] is None

    asyncio.run(run())


def test_markdown_to_telegram_html() -> None:
    src = (
        "# Title\n"
        "Hello **bold** and *italic* and `inline_code` with snake_case_var\n"
        "```python\n"
        "print('<tag>')\n"
        "```\n"
        "[link](https://example.com)"
    )
    rendered = tg_bot.markdown_to_telegram_html(src)
    assert "<b>Title</b>" in rendered
    assert "<b>bold</b>" in rendered
    assert "<i>italic</i>" in rendered
    assert "<code>inline_code</code>" in rendered
    assert "snake_case_var" in rendered
    assert '<pre><code class="language-python">print(\'&lt;tag&gt;\')</code></pre>' in rendered
    assert '<a href="https://example.com">link</a>' in rendered


def test_safe_edit_inline_message_falls_back_to_plain_on_parse_error() -> None:
    async def run() -> None:
        bot = AsyncMock()
        bot.edit_message_text.side_effect = [
            TelegramBadRequest(method=None, message="Bad Request: can't parse entities"),
            None,
        ]
        await tg_bot.safe_edit_inline_message(bot, "inline-3", "**hello**")
        assert bot.edit_message_text.await_count == 2
        first_kwargs = bot.edit_message_text.await_args_list[0].kwargs
        second_kwargs = bot.edit_message_text.await_args_list[1].kwargs
        assert first_kwargs["parse_mode"] == ParseMode.HTML
        assert second_kwargs["text"] == "**hello**"
        assert "parse_mode" not in second_kwargs

    asyncio.run(run())


def test_build_bot_session_disables_keepalive() -> None:
    session = tg_bot.build_bot_session()
    assert session.timeout == 20.0
    assert session._connector_init["force_close"] is True


def test_extract_triggered_inline_prompt() -> None:
    assert tg_bot.extract_triggered_inline_prompt("hello world") is None
    assert tg_bot.extract_triggered_inline_prompt("0") is None
    assert tg_bot.extract_triggered_inline_prompt("   ") is None
    assert tg_bot.extract_triggered_inline_prompt("explain docker 0") == "explain docker"
    assert tg_bot.extract_triggered_inline_prompt("explain docker0  ") == "explain docker"


def test_build_inline_article_has_no_reply_markup() -> None:
    article = tg_bot.build_inline_article("**Hello** world")
    assert article.reply_markup is None
    assert article.description == "**Hello** world"
    assert article.input_message_content.message_text == "<b>Hello</b> world"
    assert article.input_message_content.parse_mode == ParseMode.HTML
