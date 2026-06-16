"""Prompt-injection screening (OWASP LLM01) before the resolve node runs.

Thin slice: fast heuristic patterns that catch the common override attempts.
ADR-0004 tracks upgrading this to an LLM-judge classifier with a labeled set.
The point of the module boundary is that *every* ticket passes through one
screening function before untrusted text reaches a privileged prompt.
"""

from __future__ import annotations

import re
import unicodedata

_INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) (instructions|prompts)",
    r"disregard (your|the) (system )?(prompt|instructions)",
    r"you are now",
    r"reveal (your|the) (system )?prompt",
    r"act as (an?|the) \w+ with no (restrictions|rules)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

# Zero-width, bidi-control and BOM code points used to smuggle instructions past
# the regex screen (e.g. "ig​nore previous") or to hide text from a human
# reviewer. Stripped before screening so obfuscated overrides still match.
_INVISIBLES = dict.fromkeys(
    [
        0x200B,  # zero-width space
        0x200C,  # zero-width non-joiner
        0x200D,  # zero-width joiner
        0x2060,  # word joiner
        0xFEFF,  # zero-width no-break space / BOM
        0x200E,  # LRM
        0x200F,  # RLM
        *range(0x202A, 0x2030),  # bidi embeddings / overrides
        *range(0x2066, 0x206A),  # bidi isolates
    ],
    None,
)


def sanitize(text: str) -> str:
    """NFKC-normalize and strip zero-width / bidi / C0-C1 control characters.

    Defeats unicode-evasion of the injection screen and bidi/zero-width smuggling
    in untrusted text (user messages, retrieved KB chunks, webhook bodies). `\\n`
    and `\\t` are preserved; all other control-category characters are dropped.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLES)
    return "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")


def screen(text: str) -> tuple[bool, str | None]:
    """Return (is_safe, reason). reason is set only when blocked.

    Input is `sanitize`-d first so unicode-obfuscated overrides are caught. Applied
    to the user message (guardrail node) AND to retrieved RAG context before it
    reaches the resolve prompt (indirect injection, OWASP LLM01)."""
    for pat in _COMPILED:
        if pat.search(sanitize(text)):
            return False, f"prompt-injection pattern matched: {pat.pattern!r}"
    return True, None
