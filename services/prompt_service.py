"""Load agent prompts from the prompts/ directory.

Prompts are text files so that behaviour can be reviewed and changed without
touching Python code. Placeholders use ``$name`` (string.Template), which keeps
JSON braces in the prompt intact.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class PromptError(RuntimeError):
    pass


@lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise PromptError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PromptError(f"Prompt file is empty: {path}")
    return text


def render_prompt(name: str, **values: object) -> str:
    template = Template(load_prompt(name))
    try:
        return template.substitute(**values)
    except KeyError as exc:
        raise PromptError(f"Missing value for prompt placeholder {exc} in {name}.txt") from exc
