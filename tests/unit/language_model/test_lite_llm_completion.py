# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""response_format_json_object must reach LiteLLM as JSON mode."""

from unittest.mock import AsyncMock, Mock

import litellm
import pytest
from graphrag_llm.completion import create_completion
from graphrag_llm.config import ModelConfig
from pydantic import BaseModel


class _Answer(BaseModel):
    answer: str


def _model(monkeypatch: pytest.MonkeyPatch, *, is_async: bool):
    response = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"message": {"role": "assistant", "content": '{"answer": "hello"}'}}],
        usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    )
    request = (
        AsyncMock(return_value=response) if is_async else Mock(return_value=response)
    )
    monkeypatch.setattr(litellm, "acompletion" if is_async else "completion", request)
    config = ModelConfig(
        model_provider="openai",
        model="gpt-4o-mini",
        api_key="not-used",
        metrics=None,
    )
    return create_completion(config), request


@pytest.mark.parametrize("is_async", [False, True])
async def test_json_object_sets_response_format(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    model, request = _model(monkeypatch, is_async=is_async)
    if is_async:
        await model.completion_async(
            messages="Answer in JSON.", response_format_json_object=True
        )
    else:
        model.completion(messages="Answer in JSON.", response_format_json_object=True)
    assert request.call_args.kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("is_async", [False, True])
async def test_explicit_response_format_wins_over_json_object(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    model, request = _model(monkeypatch, is_async=is_async)
    if is_async:
        result = await model.completion_async(
            messages="Answer in JSON.",
            response_format=_Answer,
            response_format_json_object=True,
        )
    else:
        result = model.completion(
            messages="Answer in JSON.",
            response_format=_Answer,
            response_format_json_object=True,
        )
    assert request.call_args.kwargs["response_format"] is _Answer
    assert result.formatted_response == _Answer(answer="hello")


@pytest.mark.parametrize("is_async", [False, True])
async def test_no_json_object_leaves_response_format_unset(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    model, request = _model(monkeypatch, is_async=is_async)
    if is_async:
        await model.completion_async(messages="hello")
    else:
        model.completion(messages="hello")
    assert request.call_args.kwargs["response_format"] is None
