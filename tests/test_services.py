import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from voice import clinic, config, llm

FACTS = {"name": "Клиника", "today": "2026-12-01", "hours": "С 9 до 20"}


@pytest.mark.parametrize("data", [FACTS, {}, {**FACTS, "today": "x"}, {**FACTS, "hours": ""}])
def test_clinic(monkeypatch, data):
    monkeypatch.setattr(config, "STAND_URL", "http://clinic.test")
    with patch("voice.clinic.httpx.AsyncClient") as factory:
        client = factory.return_value.__aenter__.return_value
        client.request = AsyncMock(
            return_value=httpx.Response(
                200, json=data, request=httpx.Request("GET", "http://clinic.test/clinic")
            )
        )
        if data == FACTS:
            assert asyncio.run(clinic.get_facts()) == FACTS
        else:
            with pytest.raises(ValueError):
                asyncio.run(clinic.get_facts())
        assert factory.call_args.kwargs["base_url"] == config.STAND_URL
        client.request.assert_awaited_once_with("GET", "/clinic")


def response(text="Ответ", reason="stop", tokens=17):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(completion_tokens=tokens, total_tokens=200)
        if tokens is not None
        else None,
    )


@pytest.fixture
def model():
    with patch("voice.llm.AsyncOpenAI") as factory:
        create = AsyncMock()
        factory.return_value.__aenter__.return_value.chat.completions.create = create
        yield factory, create


def test_generation_options_and_visible_text(monkeypatch, model):
    factory, create = model
    monkeypatch.setattr(config, "LLM_BASE_URL", "http://model.test/v1")
    monkeypatch.setattr(config, "LLM_MODEL", "test-model")
    create.return_value = response("<think>внутренний текст</think>**С 9 до 20**")
    assert asyncio.run(llm.answer("Часы?", FACTS)) == ("С 9 до 20", 17)
    assert factory.call_args.kwargs["base_url"] == config.LLM_BASE_URL
    assert factory.call_args.kwargs["max_retries"] == 0
    create.assert_awaited_once()
    params = create.await_args.kwargs
    assert params["temperature"] == 0 and params["seed"] == 42
    assert params["model"] == config.LLM_MODEL and params["reasoning_effort"] == "none"
    system, question = params["messages"]
    assert system["role"] == "system" and all(v in system["content"] for v in FACTS.values())
    assert question == {"role": "user", "content": "Часы?"}


@pytest.mark.parametrize(
    "result",
    [
        response(""),
        response(None),
        response("<think>скрыто"),
        response(reason="length"),
        SimpleNamespace(choices=[]),
        response(tokens=None),
        response(tokens=-1),
        response(tokens=True),
        response(tokens=1.5),
        response(tokens="1"),
        response(tokens=0),
    ],
)
def test_invalid_completion_is_not_success(model, result):
    _, create = model
    create.return_value = result
    with pytest.raises(ValueError):
        asyncio.run(llm.answer("Вопрос", FACTS))
    create.assert_awaited_once()
