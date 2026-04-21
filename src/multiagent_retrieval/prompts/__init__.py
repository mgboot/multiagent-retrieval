"""Prompt template loading.

Templates use `string.Template` syntax (``$var`` / ``${var}``) so we can keep
literal ``{`` and ``}`` characters (e.g. JSON examples) inside the prompt text
without escaping.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

_PROMPT_DIR = Path(__file__).parent


@lru_cache(maxsize=16)
def _load_raw(name: str) -> str:
    path = _PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def load_prompt(name: str) -> str:
    """Return the raw template text."""
    return _load_raw(name)


def render(name: str, /, **vars: str) -> str:
    """Render a template with `string.Template` substitution.

    Missing variables raise ``KeyError`` (via ``substitute``) so prompt bugs
    fail loudly during development.
    """
    return Template(_load_raw(name)).substitute(**vars)


__all__ = ["load_prompt", "render"]
