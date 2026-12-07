"""Shared pytest fixtures and markers."""

import os

import pytest


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Skip @pytest.mark.integration tests when DATABASE_URL is unset."""
    if os.environ.get("DATABASE_URL", "").strip():
        return

    skip_integration = pytest.mark.skip(
        reason="DATABASE_URL is unset; skipping database integration test."
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
