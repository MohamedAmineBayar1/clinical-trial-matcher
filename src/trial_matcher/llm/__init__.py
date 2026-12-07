"""Provider-agnostic LLM, embedding, prompt loading, and tracing utilities."""

from trial_matcher.llm.base import (
    CallMetadata,
    EmbeddingClient,
    EmbeddingResult,
    LLMClient,
    StructuredOutputError,
    StructuredResult,
)
from trial_matcher.llm.factory import create_embedding_client, create_llm_client
from trial_matcher.llm.gemini import GeminiClient
from trial_matcher.llm.openai_compat import OpenAICompatClient
from trial_matcher.llm.prompts import PromptTemplate, load_prompt
from trial_matcher.llm.tracing import LangfuseTracer, TracedLLMClient

__all__ = [
    "CallMetadata",
    "EmbeddingClient",
    "EmbeddingResult",
    "GeminiClient",
    "LLMClient",
    "LangfuseTracer",
    "OpenAICompatClient",
    "PromptTemplate",
    "StructuredOutputError",
    "StructuredResult",
    "TracedLLMClient",
    "create_embedding_client",
    "create_llm_client",
    "load_prompt",
]
