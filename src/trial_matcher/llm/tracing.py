"""Optional Langfuse tracing wrapper (no-op when unconfigured)."""

from __future__ import annotations

from typing import Any

from trial_matcher.config import Settings
from trial_matcher.llm.base import CallMetadata, LLMClient, StructuredResult, T


class LangfuseTracer:
    """Thin Langfuse wrapper that is a no-op when Langfuse keys are unset."""

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self._client: Any | None = None
        if client is not None:
            self._client = client
        elif settings.langfuse_enabled:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )

    @property
    def enabled(self) -> bool:
        """Return True when a Langfuse client is active."""
        return self._client is not None

    def record_generation(
        self,
        *,
        metadata: CallMetadata,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        """Record an LLM generation event if tracing is enabled; otherwise no-op."""
        if self._client is None:
            return

        trace_name = prompt_name or "llm.complete_structured"
        trace_meta: dict[str, Any] = {
            "prompt_name": prompt_name,
            "prompt_version": prompt_version,
            "latency_ms": round(metadata.latency_ms, 2),
            "estimated_cost_usd": metadata.estimated_cost_usd,
        }
        trace = self._client.trace(name=trace_name, metadata=trace_meta)
        trace.generation(
            name=trace_name,
            model=metadata.model,
            metadata=trace_meta,
            usage={
                "input": metadata.input_tokens,
                "output": metadata.output_tokens,
            },
        )


class TracedLLMClient:
    """Decorator around an LLMClient that records telemetry via LangfuseTracer."""

    def __init__(self, inner: LLMClient, tracer: LangfuseTracer) -> None:
        self._inner = inner
        self._tracer = tracer

    def complete_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int | None = None,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> StructuredResult[T]:
        """Delegate to the inner LLMClient and record generation metadata."""
        result = self._inner.complete_structured(prompt, schema, max_retries=max_retries)
        self._tracer.record_generation(
            metadata=result.metadata,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )
        return result
