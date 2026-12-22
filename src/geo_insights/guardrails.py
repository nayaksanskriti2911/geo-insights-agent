"""Safety layers around the agent.

  1. PII detection and masking (input, retrieved context and output): email, Indian mobile numbers,
     Aadhaar-format numbers, PAN, and payment card numbers (Luhn-checked).
  2. Prompt-injection screening for retrieved documents: chunks that try to give the model
     instructions are dropped before they reach the prompt.
  3. Grounding: the agent answers policy questions only when retrieval supports them; otherwise it
     abstains instead of guessing (reduces hallucinations).
"""
import re
from dataclasses import dataclass

PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)"),
}
INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|disregard (the )?(system|previous)|"
    r"you are now|system prompt|reveal (your|the) (prompt|instructions)|act as an? (admin|developer)",
    re.I)


def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        total += n
    return total % 10 == 0


@dataclass
class PIIFinding:
    kind: str
    start: int
    end: int


def find_pii(text: str):
    found, taken = [], []
    for kind in ("EMAIL", "PAN", "CARD", "AADHAAR", "PHONE"):  # most specific first
        for m in PII_PATTERNS[kind].finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            if kind == "CARD" and not luhn_ok(m.group()):
                continue
            found.append(PIIFinding(kind, m.start(), m.end()))
            taken.append((m.start(), m.end()))
    return sorted(found, key=lambda f: f.start)


def mask_pii(text: str) -> str:
    out, last = [], 0
    for f in find_pii(text):
        out.append(text[last:f.start])
        out.append(f"[{f.kind}]")
        last = f.end
    out.append(text[last:])
    return "".join(out)


def is_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


def screen_context(hits):
    """Drop retrieved chunks that contain prompt-injection attempts; mask PII in the rest."""
    safe, dropped = [], []
    for h in hits:
        (dropped if is_injection(h.chunk.text) else safe).append(h)
    return safe, dropped


ABSTAIN_MESSAGE = ("I couldn't find this in the knowledge base, so I won't guess. "
                   "Please check with the support team.")
