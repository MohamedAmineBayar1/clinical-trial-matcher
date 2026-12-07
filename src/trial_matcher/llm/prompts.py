"""Versioned prompt loader for markdown prompt files."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

_DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"


class PromptTemplate(BaseModel):
    """A versioned prompt loaded from prompts/<name>_v<N>.md."""

    name: str
    version: str
    description: str
    text: str

    def render(self, **kwargs: object) -> str:
        """Format the prompt body with keyword arguments."""
        return self.text.format(**kwargs)


def _parse_frontmatter(raw: str, path: Path) -> tuple[dict[str, str], str]:
    """Parse a minimal key: value frontmatter block delimited by '---' lines."""
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Prompt file {path} must start with '---' frontmatter header.")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        raise ValueError(f"Prompt file {path} is missing closing '---' frontmatter delimiter.")

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        meta[key.strip().lower()] = value.strip()

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def load_prompt(
    name: str,
    version: int | str = 1,
    prompts_dir: Path | None = None,
) -> PromptTemplate:
    """Load prompts/<name>_v<version>.md and return its text and metadata."""
    version_str = str(version).lstrip("v")
    base_dir = prompts_dir if prompts_dir is not None else _DEFAULT_PROMPTS_DIR
    path = base_dir / f"{name}_v{version_str}.md"

    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw, path)

    if "version" not in meta or "description" not in meta:
        raise ValueError(f"Prompt file {path} frontmatter must define 'version' and 'description'.")

    return PromptTemplate(
        name=name,
        version=meta["version"],
        description=meta["description"],
        text=body,
    )
