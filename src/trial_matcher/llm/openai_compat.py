"""OpenAI-compatible adapter for OpenRouter and local LLM servers (Ollama/vLLM)."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI

from trial_matcher.config import estimate_cost_usd
from trial_matcher.llm.base import (
    CallMetadata,
    EmbeddingResult,
    StructuredResult,
    T,
    execute_structured_with_retries,
)


class OpenAICompatClient:
    """LLMClient and EmbeddingClient for OpenAI-compatible HTTP APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        embedding_model: str,
        max_retries: int = 2,
        client: Any | None = None,
        http_client: Any | None = None,
    ) -> None:
        self._client: Any = (
            client
            if client is not None
            else OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
        )
        self._model = model
        self._embedding_model = embedding_model
        self._max_retries = max_retries

    def complete_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int | None = None,
    ) -> StructuredResult[T]:
        """Generate structured JSON validated against schema."""
        retries = self._max_retries if max_retries is None else max_retries
        schema_json = json.dumps(schema.model_json_schema(), indent=2)

        def _call(current_prompt: str) -> tuple[str, int, int]:
            full_prompt = (
                f"{current_prompt}\n\n"
                "Respond ONLY with valid JSON conforming to this JSON Schema:\n"
                f"{schema_json}"
            )
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": full_prompt}],
                response_format={"type": "json_object"},
            )
            usage = getattr(response, "usage", None)
            in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            choices = getattr(response, "choices", None) or []
            content = ""
            if choices:
                message = getattr(choices[0], "message", None)
                content = str(getattr(message, "content", "") or "")
            return content, in_tokens, out_tokens

        return execute_structured_with_retries(
            model=self._model,
            prompt=prompt,
            schema=schema,
            raw_caller=_call,
            max_retries=retries,
        )

    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Compute embeddings for a list of strings."""
        if not texts:
            return EmbeddingResult(
                vectors=[],
                metadata=CallMetadata(
                    model=self._embedding_model,
                    estimated_cost_usd=estimate_cost_usd(self._embedding_model, 0, 0),
                ),
            )

        start = time.perf_counter()
        response = self._client.embeddings.create(
            model=self._embedding_model,
            input=texts,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        usage = getattr(response, "usage", None)
        in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        data = getattr(response, "data", None) or []
        vectors = [list(getattr(item, "embedding", [])) for item in data]
        return EmbeddingResult(
            vectors=vectors,
            metadata=CallMetadata(
                model=self._embedding_model,
                input_tokens=in_tokens,
                output_tokens=0,
                latency_ms=latency_ms,
                estimated_cost_usd=estimate_cost_usd(self._embedding_model, in_tokens, 0),
            ),
        )
