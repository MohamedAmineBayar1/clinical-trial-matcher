"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SAFETY_NOTICE = (
    "DECISION SUPPORT ONLY — NOT MEDICAL ADVICE. "
    "SYNTHETIC PATIENT DATA ONLY — DO NOT INPUT REAL PATIENT INFORMATION (PHI)."
)

LLMProvider = Literal["gemini", "openrouter", "local"]

# Approximate USD per 1M tokens: (input_per_1m, output_per_1m).
# Unknown models return None from estimate_cost_usd().
MODEL_PRICE_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "text-embedding-004": (0.00, 0.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return estimated USD cost for a call, or None if model is not in the price table."""
    prices = MODEL_PRICE_PER_1M_USD.get(model)
    if prices is None:
        return None
    in_price, out_price = prices
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


class Settings(BaseSettings):
    """Runtime settings for Clinical Trial Matcher."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str | None = None

    llm_provider: LLMProvider = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_max_retries: int = 2
    embedding_provider: LLMProvider = "gemini"
    embedding_model: str = "text-embedding-004"

    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    local_llm_base_url: str = "http://localhost:11434/v1"
    local_llm_api_key: str = "local"

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator(
        "database_url",
        "gemini_api_key",
        "openrouter_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @property
    def langfuse_enabled(self) -> bool:
        """Return True when both Langfuse keys are configured."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
