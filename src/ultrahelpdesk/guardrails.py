"""Prompt-injection screening (OWASP LLM01) before the resolve node runs.

Thin slice: fast heuristic patterns that catch the common override attempts.
ADR-0004 tracks upgrading this to an LLM-judge classifier with a labeled set.
The point of the module boundary is that *every* ticket passes through one
screening function before untrusted text reaches a privileged prompt.
"""

from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) (instructions|prompts)",
    r"disregard (your|the) (system )?(prompt|instructions)",
    r"you are now",
    r"reveal (your|the) (system )?prompt",
    r"act as (an?|the) \w+ with no (restrictions|rules)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def screen(text: str) -> tuple[bool, str | None]:
    """Return (is_safe, reason). reason is set only when blocked."""
    for pat in _COMPILED:
        if pat.search(text):
            return False, f"prompt-injection pattern matched: {pat.pattern!r}"
    return True, None
