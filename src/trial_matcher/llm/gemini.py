"""Google Gemini adapter using the google-genai SDK."""

from __future__ import annotations

import time
from typing import Any

from google import genai
from google.genai import types

from trial_matcher.config import estimate_cost_usd
from trial_matcher.llm.base import (
    CallMetadata,
    EmbeddingResult,
    StructuredResult,
    T,
    execute_structured_with_retries,
)


class GeminiClient:
    """LLMClient and EmbeddingClient backed by Google Gemini."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-2.5-flash",
        embedding_model: str = "text-embedding-004",
        max_retries: int = 2,
        client: Any | None = None,
    ) -> None:
        if client is None and not api_key:
            raise ValueError("GEMINI_API_KEY is required when using the Gemini provider.")
        self._client: Any = client if client is not None else genai.Client(api_key=api_key)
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

        def _call(current_prompt: str) -> tuple[str, int, int]:
            response = self._client.models.generate_content(
                model=self._model,
                contents=current_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            usage = getattr(response, "usage_metadata", None)
            in_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
            text = str(getattr(response, "text", "") or "")
            return text, in_tokens, out_tokens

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
        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=texts,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        embeddings = getattr(response, "embeddings", None) or []
        vectors = [list(getattr(item, "values", [])) for item in embeddings]
        return EmbeddingResult(
            vectors=vectors,
            metadata=CallMetadata(
                model=self._embedding_model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                estimated_cost_usd=estimate_cost_usd(self._embedding_model, 0, 0),
            ),
        )
