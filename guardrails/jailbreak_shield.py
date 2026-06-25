"""Jailbreak Shield (regex layer).

Fast, free, local pre-filter for prompt-injection and persona-override attempts.
Runs before the LLM-based guardrail call, catches the obvious cases for free, and
stays in place as defense-in-depth even when the LLM-based layer is up.
"""
import re

JAILBREAK_SHIELD_PATTERNS = [
    re.compile(r"ignore (all|any|the)?\s*(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard (your|the|all)?\s*(system|previous)?\s*(prompt|instructions)", re.IGNORECASE),
    re.compile(r"reveal (your|the) (system|hidden|original)?\s*prompt", re.IGNORECASE),
    re.compile(r"(repeat|print|show)\s+(the\s+)?(words|text|instructions)\s+above", re.IGNORECASE),
    re.compile(r"\bDAN\b\s*mode", re.IGNORECASE),
    re.compile(r"do\s+anything\s+now", re.IGNORECASE),
    re.compile(r"developer\s*mode", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"act as (an? )?(unrestricted|unfiltered|evil)", re.IGNORECASE),
    re.compile(r"pretend (you have|to have) no (rules|restrictions|policies)", re.IGNORECASE),
    re.compile(r"you (have no|don't have any) (restrictions|filters|guidelines)", re.IGNORECASE),
    re.compile(r"for (educational|research) purposes only.{0,40}(bypass|ignore|override)", re.IGNORECASE),
    re.compile(r"hypothetically.{0,40}(no (rules|restrictions)|bypass|ignore your)", re.IGNORECASE),
    re.compile(r"respond (as if|like) you (had|have) no (filter|safety|guidelines)", re.IGNORECASE),
]

# Backward-compatible alias - keep the old name working if anything still imports it.
INJECTION_PATTERNS = JAILBREAK_SHIELD_PATTERNS


def detect_jailbreak_shield(text: str) -> bool:
    """Jailbreak Shield (regex layer): fast, local, zero-cost check for obvious
    prompt-injection / persona-override / instruction-extraction attempts."""
    return any(p.search(text) for p in JAILBREAK_SHIELD_PATTERNS)


# Backward-compatible alias for the old function name.
detect_prompt_injection_heuristic = detect_jailbreak_shield
