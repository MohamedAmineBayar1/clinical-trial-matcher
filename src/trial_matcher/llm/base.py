"""Provider-agnostic LLM and embedding protocols plus shared retry logic."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from trial_matcher.config import estimate_cost_usd

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """Raised when an LLM fails to produce valid structured output after retries."""


class CallMetadata(BaseModel):
    """Telemetry and cost metadata for a single LLM or embedding call."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class StructuredResult(Generic[T]):
    """Validated Pydantic object returned by an LLM together with call metadata."""

    data: T
    metadata: CallMetadata


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Embedding vectors together with call metadata."""

    vectors: list[list[float]]
    metadata: CallMetadata


@runtime_checkable
class LLMClient(Protocol):
    """Thin provider-agnostic interface for structured LLM completions."""

    def complete_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int | None = None,
    ) -> StructuredResult[T]:
        """Run a prompt and return a validated Pydantic instance + metadata."""
        ...


@runtime_checkable
class EmbeddingClient(Protocol):
    """Thin provider-agnostic interface for text embeddings."""

    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Return one embedding vector per input text + metadata."""
        ...


def _strip_json_fences(raw_text: str) -> str:
    """Remove surrounding markdown code fences if a model wraps JSON in them."""
    stripped = raw_text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def execute_structured_with_retries(
    *,
    model: str,
    prompt: str,
    schema: type[T],
    raw_caller: Callable[[str], tuple[str, int, int]],
    max_retries: int,
) -> StructuredResult[T]:
    """Call raw_caller, validate JSON against schema, and retry with error feedback."""
    total_input_tokens = 0
    total_output_tokens = 0
    current_prompt = prompt
    last_error: Exception | None = None
    start = time.perf_counter()

    for attempt in range(max_retries + 1):
        raw_text, in_tokens, out_tokens = raw_caller(current_prompt)
        total_input_tokens += in_tokens
        total_output_tokens += out_tokens

        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
            validated = schema.model_validate(parsed)
            latency_ms = (time.perf_counter() - start) * 1000.0
            return StructuredResult(
                data=validated,
                metadata=CallMetadata(
                    model=model,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    latency_ms=latency_ms,
                    estimated_cost_usd=estimate_cost_usd(
                        model, total_input_tokens, total_output_tokens
                    ),
                ),
            )
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            if attempt < max_retries:
                current_prompt = (
                    f"{prompt}\n\n"
                    "Your previous response was invalid JSON or failed schema validation.\n"
                    f"Validation error: {exc}\n"
                    "Return ONLY valid JSON matching the requested schema."
                )

    raise StructuredOutputError(
        f"Failed to obtain valid {schema.__name__} from {model} "
        f"after {max_retries + 1} attempt(s): {last_error}"
    ) from last_error
