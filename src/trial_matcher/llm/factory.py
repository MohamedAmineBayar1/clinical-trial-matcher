"""Factory helpers for constructing LLM and embedding clients from Settings."""

from __future__ import annotations

from trial_matcher.config import LLMProvider, Settings
from trial_matcher.llm.base import EmbeddingClient, LLMClient
from trial_matcher.llm.gemini import GeminiClient
from trial_matcher.llm.openai_compat import OpenAICompatClient
from trial_matcher.llm.tracing import LangfuseTracer, TracedLLMClient


def _build_provider_client(
    *,
    provider: LLMProvider,
    settings: Settings,
) -> GeminiClient | OpenAICompatClient:
    if provider == "gemini":
        return GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            embedding_model=settings.embedding_model,
            max_retries=settings.llm_max_retries,
        )
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when using the OpenRouter provider.")
        return OpenAICompatClient(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            model=settings.llm_model,
            embedding_model=settings.embedding_model,
            max_retries=settings.llm_max_retries,
        )
    if provider == "local":
        return OpenAICompatClient(
            api_key=settings.local_llm_api_key,
            base_url=settings.local_llm_base_url,
            model=settings.llm_model,
            embedding_model=settings.embedding_model,
            max_retries=settings.llm_max_retries,
        )
    raise ValueError(f"Unsupported provider: {provider}")


def create_llm_client(settings: Settings) -> TracedLLMClient:
    """Create the configured LLMClient wrapped with optional Langfuse tracing."""
    inner: LLMClient = _build_provider_client(provider=settings.llm_provider, settings=settings)
    tracer = LangfuseTracer(settings)
    return TracedLLMClient(inner=inner, tracer=tracer)


def create_embedding_client(settings: Settings) -> EmbeddingClient:
    """Create the configured EmbeddingClient from Settings."""
    return _build_provider_client(provider=settings.embedding_provider, settings=settings)
