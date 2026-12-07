"""Manual smoke-test script for verifying configured LLM provider connectivity.

Usage:
    uv run python scripts/smoke_llm.py

Never run in CI. Requires provider credentials in .env (or local LLM server).
"""

from __future__ import annotations

from pydantic import BaseModel

from trial_matcher.config import SAFETY_NOTICE, get_settings
from trial_matcher.llm import create_llm_client, load_prompt


class SmokeSummary(BaseModel):
    """Tiny structured schema for smoke testing."""

    age: int
    primary_condition: str
    medications: list[str]


def main() -> None:
    """Run one structured completion against the configured provider."""
    print(SAFETY_NOTICE)
    settings = get_settings()
    prompt_tmpl = load_prompt("smoke_test", version=1)
    rendered = prompt_tmpl.render(
        note="Synthetic 58-year-old patient with type 2 diabetes mellitus taking metformin."
    )

    client = create_llm_client(settings)
    result = client.complete_structured(
        rendered,
        SmokeSummary,
        prompt_name=prompt_tmpl.name,
        prompt_version=prompt_tmpl.version,
    )

    print("Prompt:", f"{prompt_tmpl.name} ({prompt_tmpl.version})")
    print("Data:", result.data.model_dump_json(indent=2))
    print("Metadata:", result.metadata.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
