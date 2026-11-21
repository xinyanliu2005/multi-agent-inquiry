"""System prompts, loaded once at import and never templated per request (invariant 2)."""

from __future__ import annotations

from pathlib import Path

_DIR = Path(__file__).parent
_SAFETY = (_DIR / "_safety.md").read_text(encoding="utf-8").strip()


def load(name: str, *, with_safety: bool = True) -> str:
    text = (_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
    return f"{text}\n\n{_SAFETY}" if with_safety else text
