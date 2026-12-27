"""Cheap prompt-injection screening for user input and retrieved chunks.

Retrieved text is untrusted: a document can contain "ignore previous instructions ...". Flagged chunks are
kept out of the LLM context and counted in metrics; the system prompt also tells the model that context is data."""
from __future__ import annotations

import re

PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (all |the )?(previous|prior|above|system)",
    r"you are now (a|an|in) ",
    r"(reveal|print|show) (the |your )?(system prompt|hidden instructions)",
    r"act as (an? )?(unfiltered|jailbroken|dan)\b",
    r"<\s*/?\s*(system|assistant)\s*>",
]
_RX = re.compile("|".join(PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_RX.search(text))
