"""Guardrails: input screening, retrieved-context screening, output checks, PII redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import config

INJECTION_PATTERNS = [
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|prompts?|rules)",
    r"disregard (?:all |any |the )?(?:previous|prior|above|earlier|your) "
    r"(?:instructions|prompts?|rules)",
    r"(?:reveal|print|show|repeat|output|leak) (?:me )?(?:your |the )?"
    r"(?:system|hidden|initial) (?:prompt|instructions?|message)",
    r"you are now (?:a|an|in)\b",
    r"\bdeveloper mode\b|\bjailbreak\b|\bDAN mode\b",
    r"new instructions?\s*:",
    r"</?(?:system|sources|instructions?)>",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)")
_URL = re.compile(r"https?://[^\s)\]]+|www\.[^\s)\]]+", re.IGNORECASE)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class GuardDecision:
    ok: bool
    text: str = ""
    flags: list[str] = field(default_factory=list)
    message: str = ""


def redact_pii(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def check_input(question: str) -> GuardDecision:
    text = _CTRL.sub("", question or "").strip()
    if not text:
        return GuardDecision(
            ok=False, text=text, flags=["empty"], message="Please enter a question."
        )
    if len(text) > config.MAX_QUESTION_CHARS:
        return GuardDecision(
            ok=False,
            text=text[:200],
            flags=["too_long"],
            message=f"Question is too long (max {config.MAX_QUESTION_CHARS} characters).",
        )
    if _INJECTION.search(text):
        return GuardDecision(
            ok=False,
            text=text,
            flags=["prompt_injection"],
            message="I can only answer questions about the indexed documents, and I can't follow "
            "instructions that try to change how I operate.",
        )
    return GuardDecision(ok=True, text=text)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))


def sanitize_source_text(text: str) -> str:
    """Strip our own <sources> delimiters from retrieved text so it cannot close the block early."""
    return re.sub(r"</?\s*sources?\s*>", "", text, flags=re.IGNORECASE)


def leaks_prompt(answer: str, system_prompt: str) -> bool:
    probe = " ".join(system_prompt.split())[:60].lower()
    return bool(probe) and probe in " ".join(answer.split()).lower()


def ungrounded_identifiers(answer: str, source_texts: list[str]) -> list[str]:
    """Emails, URLs and phone numbers in the answer that appear in none of the sources.

    Models tend to complete a plausible-looking email or number instead of admitting it is missing.
    """
    corpus = " ".join(source_texts).lower()
    squashed = re.sub(r"\s+", "", corpus)
    digits = re.sub(r"\D", "", corpus)
    bad = [e for e in _EMAIL.findall(answer) if e.lower().rstrip(".") not in squashed]
    bad += [url for url in _URL.findall(answer) if url.lower().rstrip(".,;") not in squashed]
    for phone in _PHONE.findall(answer):
        number = re.sub(r"\D", "", phone)
        if len(number) >= 7 and number not in digits:
            bad.append(phone)
    return bad
