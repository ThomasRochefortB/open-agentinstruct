import asyncio
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from open_agentinstruct.agents.async_chat import async_chat_completion
from open_agentinstruct.cli import main_async, setup_parser


@pytest.fixture(autouse=True)
def openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def response(status=200, *, body=None, headers=None):
    request = MagicMock()
    request.__aenter__.return_value.status = status
    request.__aenter__.return_value.headers = headers or {}
    request.__aenter__.return_value.json = AsyncMock(return_value=body)
    return request


def test_completion_sends_openrouter_request_and_returns_trimmed_text():
    session = MagicMock()
    session.post.return_value = response(
        body={"choices": [{"message": {"content": " answer "}}]}
    )
    with patch("aiohttp.ClientSession") as client:
        client.return_value.__aenter__.return_value = session
        assert asyncio.run(async_chat_completion("system", "user")) == "answer"

    session.post.assert_called_once_with(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": "Bearer test-key"},
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "user"},
            ],
            "temperature": 0.3,
        },
        allow_redirects=False,
    )
    client.return_value.__aexit__.assert_awaited_once()


def test_retries_rate_limits_and_provider_errors_with_backoff():
    session = MagicMock()
    session.post.side_effect = [
        response(429, headers={"Retry-After": "7"}),
        response(body={"error": {"code": 502}}),
        response(body={"choices": [{"message": {"content": "ok"}}]}),
    ]
    with patch("open_agentinstruct.agents.async_chat.asyncio.sleep", new_callable=AsyncMock) as sleep:
        assert asyncio.run(async_chat_completion("system", "user", session=session)) == "ok"

    assert sleep.await_args_list[0] == call(7)
    assert 2 <= sleep.await_args_list[1].args[0] <= 2.2
    assert session.post.call_count == 3


def test_permanent_errors_do_not_retry():
    session = MagicMock()
    session.post.return_value = response(401)
    assert asyncio.run(async_chat_completion("system", "user", session=session)) is None
    session.post.assert_called_once()


def test_missing_key_fails_before_starting_generation(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    args = setup_parser().parse_args(["--pdf-dir", "seeds"])
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        asyncio.run(main_async(args))


def test_cli_reuses_openrouter_session_with_selected_model(monkeypatch, tmp_path):
    monkeypatch.setenv("OAI_MODEL", "gpt-4o-mini")
    parser = setup_parser()
    assert parser.parse_args([]).model == "openai/gpt-4o-mini"
    args = parser.parse_args([
        "--pdf-dir", "seeds",
        "--model", "openrouter/auto",
        "--cache-dir", str(tmp_path / "cache"),
        "--output-dir", str(tmp_path / "output"),
    ])
    session = MagicMock()
    session.post.return_value = response(
        body={"choices": [{"message": {"content": "ok"}}]}
    )

    async def process_task(task_name, current_args, complete):
        assert await complete("system", "first") == "ok"
        assert await complete("system", "second") == "ok"

    with patch("aiohttp.ClientSession") as client, patch(
        "open_agentinstruct.cli.process_task", side_effect=process_task
    ):
        client.return_value.__aenter__.return_value = session
        asyncio.run(main_async(args))

    client.assert_called_once()
    assert [request.kwargs["json"]["model"] for request in session.post.call_args_list] == [
        "openrouter/auto", "openrouter/auto"
    ]
    client.return_value.__aexit__.assert_awaited_once()
