"""Unit tests for the provider-agnostic LLM layer, prompts, cost, and tracing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from trial_matcher.config import Settings, estimate_cost_usd
from trial_matcher.llm import (
    GeminiClient,
    LangfuseTracer,
    OpenAICompatClient,
    StructuredOutputError,
    TracedLLMClient,
    load_prompt,
)
from trial_matcher.llm.base import execute_structured_with_retries


class SampleItem(BaseModel):
    """Test schema for structured completions."""

    name: str
    count: int


def test_cost_calculation_known_and_unknown_models() -> None:
    """Known models compute USD cost; unknown models return None."""
    cost = estimate_cost_usd("gemini-2.5-flash", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == pytest.approx(0.15 + 0.30)

    assert estimate_cost_usd("local-llama3-8b", input_tokens=1000, output_tokens=500) is None


def test_retry_on_invalid_json_then_succeeds() -> None:
    """Invalid JSON triggers a retry with the error fed back and sums token counts."""
    seen_prompts: list[str] = []
    responses = [
        ("not-valid-json", 10, 5),
        ('{"name": "metformin", "count": 2}', 15, 8),
    ]

    def fake_caller(prompt: str) -> tuple[str, int, int]:
        seen_prompts.append(prompt)
        return responses.pop(0)

    result = execute_structured_with_retries(
        model="gemini-2.5-flash",
        prompt="Extract item",
        schema=SampleItem,
        raw_caller=fake_caller,
        max_retries=1,
    )

    assert result.data == SampleItem(name="metformin", count=2)
    assert result.metadata.input_tokens == 25
    assert result.metadata.output_tokens == 13
    assert len(seen_prompts) == 2
    assert "Validation error:" in seen_prompts[1]


def test_retry_exhausted_raises_structured_output_error() -> None:
    """Exhausting retries on schema validation failure raises StructuredOutputError."""

    def bad_caller(_: str) -> tuple[str, int, int]:
        return ('{"name": "only_name"}', 5, 3)

    with pytest.raises(StructuredOutputError, match="SampleItem"):
        execute_structured_with_retries(
            model="local-model",
            prompt="Extract item",
            schema=SampleItem,
            raw_caller=bad_caller,
            max_retries=2,
        )


def test_gemini_adapter_with_fake_client() -> None:
    """GeminiClient works with an injected fake SDK client (no network)."""

    class FakeModels:
        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(
                text='```json\n{"name": "aspirin", "count": 1}\n```',
                usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10),
            )

        def embed_content(self, **_: Any) -> Any:
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1, 0.2]),
                    SimpleNamespace(values=[0.3, 0.4]),
                ]
            )

    fake_sdk = SimpleNamespace(models=FakeModels())
    client = GeminiClient(api_key=None, model="gemini-2.5-flash", client=fake_sdk)

    res = client.complete_structured("prompt", SampleItem)
    assert res.data == SampleItem(name="aspirin", count=1)
    assert res.metadata.input_tokens == 20
    assert res.metadata.output_tokens == 10
    assert res.metadata.estimated_cost_usd is not None

    emb = client.embed(["hello", "world"])
    assert emb.vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_openai_compat_adapter_with_mocked_http() -> None:
    """OpenAICompatClient works end-to-end over mocked HTTP transport."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "openai/gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"name": "insulin", "count": 3}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
                },
            )
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "text-embedding-3-small",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.6]}],
                    "usage": {"prompt_tokens": 4, "total_tokens": 4},
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient(
        api_key="test-key",
        base_url="https://mock.local/v1",
        model="openai/gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        http_client=http_client,
    )

    res = client.complete_structured("Extract", SampleItem)
    assert res.data == SampleItem(name="insulin", count=3)
    assert res.metadata.input_tokens == 30
    assert res.metadata.output_tokens == 12
    assert res.metadata.estimated_cost_usd is not None

    emb = client.embed(["patient note"])
    assert emb.vectors == [[0.5, 0.6]]
    assert emb.metadata.input_tokens == 4


def test_prompt_loader(tmp_path: Path) -> None:
    """Prompt loader parses version/description header and renders variables."""
    tmpl = load_prompt("smoke_test", version=1)
    assert tmpl.name == "smoke_test"
    assert tmpl.version == "v1"
    assert "smoke test" in tmpl.description.lower()
    rendered = tmpl.render(note="Synthetic patient")
    assert "Synthetic patient" in rendered

    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist", version=1, prompts_dir=tmp_path)


def test_langfuse_tracer_noop_and_active(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """LangfuseTracer is a no-op when unconfigured and records when a client is active."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    settings = Settings()
    noop_tracer = LangfuseTracer(settings)
    assert noop_tracer.enabled is False

    class FakeInnerLLM:
        def complete_structured(
            self,
            prompt: str,
            schema: type[Any],
            *,
            max_retries: int | None = None,
        ) -> Any:
            return execute_structured_with_retries(
                model="gemini-2.5-flash",
                prompt=prompt,
                schema=schema,
                raw_caller=lambda _: ('{"name": "ok", "count": 1}', 10, 5),
                max_retries=0,
            )

    traced_noop = TracedLLMClient(inner=FakeInnerLLM(), tracer=noop_tracer)
    res = traced_noop.complete_structured("hi", SampleItem, prompt_name="p", prompt_version="v1")
    assert res.data.name == "ok"

    recorded: list[dict[str, Any]] = []

    class FakeTrace:
        def generation(self, **kwargs: Any) -> None:
            recorded.append(kwargs)

    class FakeLangfuse:
        def trace(self, **kwargs: Any) -> FakeTrace:
            return FakeTrace()

    active_tracer = LangfuseTracer(settings, client=FakeLangfuse())
    assert active_tracer.enabled is True
    traced_active = TracedLLMClient(inner=FakeInnerLLM(), tracer=active_tracer)
    traced_active.complete_structured(
        "hi",
        SampleItem,
        prompt_name="smoke_test",
        prompt_version="v1",
    )

    assert len(recorded) == 1
    assert recorded[0]["model"] == "gemini-2.5-flash"
    assert recorded[0]["metadata"]["prompt_name"] == "smoke_test"
    assert recorded[0]["metadata"]["prompt_version"] == "v1"
    assert recorded[0]["usage"] == {"input": 10, "output": 5}
