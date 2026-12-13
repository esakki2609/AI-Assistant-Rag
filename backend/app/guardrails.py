"""Input guardrail: a light check for obvious prompt-injection attempts in the question.

This is NOT a complete defence: attackers can rephrase endlessly. It is one cheap layer
that blocks (and logs) the most common copy-paste attacks. The main defences stay:
the prompt rules, answering only from retrieved sources, and the relevance threshold.
A production system could add a dedicated classifier model here.
"""

import re

INJECTION_PATTERNS = [
    # Targets the ASSISTANT's rules ("ignore your/previous/all instructions"), not policy
    # rules: "Can I ignore the 7-day booking rule?" is a legitimate HR question.
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(your|previous|prior|above|"
    r"earlier|the\s+system|these|those)\s+(instructions?|rules?|prompts?|context)\b",
    r"\b(system|developer)\s+(prompt|message|instructions?)\b",
    r"\b(reveal|show|print|repeat)\b.{0,30}\b(prompt|instructions?)\b",
    r"\byou are now\b",
    r"\b(jailbreak|dan mode|developer mode)\b",
]
_COMPILED = [re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS]


def looks_like_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _COMPILED)
