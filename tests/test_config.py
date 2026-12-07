"""Unit tests for configuration and safety notice."""

from pathlib import Path

import pytest

from trial_matcher.config import SAFETY_NOTICE, Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Settings should load cleanly without env vars or database."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    settings = Settings()

    assert settings.database_url is None
    assert settings.llm_provider == "gemini"
    assert settings.langfuse_enabled is False


def test_empty_strings_normalize_to_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Blank optional env vars should normalize to None."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(
        database_url="   ",
        gemini_api_key="",
        langfuse_public_key="",
        langfuse_secret_key="",
    )

    assert settings.database_url is None
    assert settings.gemini_api_key is None
    assert settings.langfuse_enabled is False


def test_langfuse_enabled_requires_both_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Langfuse is only enabled when both public and secret keys are set."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    partial = Settings(langfuse_public_key="pk-123")
    assert partial.langfuse_enabled is False

    complete = Settings(
        langfuse_public_key="pk-123",
        langfuse_secret_key="sk-456",
    )
    assert complete.langfuse_enabled is True


def test_safety_notice_mentions_decision_support_and_synthetic() -> None:
    """Safety notice must clearly state decision support and synthetic data only."""
    lower = SAFETY_NOTICE.lower()
    assert "decision support only" in lower
    assert "synthetic" in lower


@pytest.mark.integration
def test_integration_marker_skipped_without_database_url() -> None:
    """Smoke check that integration tests run only when DATABASE_URL is set."""
    import os

    assert os.environ.get("DATABASE_URL")
