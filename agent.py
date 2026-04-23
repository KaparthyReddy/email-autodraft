"""Email intent and tone classification helpers with debug logging."""

from __future__ import annotations

import re
import traceback
from typing import Dict, Tuple


EMAIL_TYPES = ("request", "follow_up", "complaint", "invitation", "apology")
TONES = ("formal", "friendly")


TYPE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "request": (
        "request",
        "ask",
        "extension",
        "deadline",
        "permission",
        "support",
        "help",
        "approve",
        "reschedule",
    ),
    "follow_up": (
        "follow up",
        "following up",
        "reminder",
        "check in",
        "status",
        "update",
        "response",
    ),
    "complaint": (
        "complaint",
        "issue",
        "problem",
        "bad service",
        "delay",
        "damaged",
        "refund",
        "unsatisfied",
    ),
    "invitation": (
        "invite",
        "invitation",
        "join",
        "attend",
        "meeting",
        "event",
        "ceremony",
        "party",
    ),
    "apology": (
        "apologize",
        "apology",
        "sorry",
        "regret",
        "mistake",
        "inconvenience",
        "delay caused",
    ),
}


FORMAL_HINTS = (
    "professor",
    "manager",
    "sir",
    "madam",
    "deadline",
    "application",
    "official",
    "professional",
    "formal",
)

FRIENDLY_HINTS = (
    "friend",
    "buddy",
    "casual",
    "warm",
    "friendly",
    "team",
    "colleague",
    "hangout",
)


def log_debug(message: str) -> None:
    """Print consistent debug messages."""
    print(f"[agent] {message}")


def normalize_text(text: str) -> str:
    """Lowercase and remove excess whitespace for matching."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def classify_email_type(user_input: str) -> str:
    """Classify the email intent using lightweight keyword scoring."""
    try:
        log_debug(f"classify_email_type input={user_input!r}")
        text = normalize_text(user_input)
        scores = {email_type: 0 for email_type in EMAIL_TYPES}

        for email_type, keywords in TYPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    scores[email_type] += 1

        best_type = max(scores, key=scores.get)
        result = best_type if scores[best_type] > 0 else "request"
        log_debug(f"classify_email_type scores={scores} output={result!r}")
        return result
    except Exception:
        log_debug("classify_email_type failed; defaulting to 'request'")
        traceback.print_exc()
        return "request"


def classify_tone(user_input: str) -> str:
    """Infer whether the email should sound formal or friendly."""
    try:
        log_debug(f"classify_tone input={user_input!r}")
        text = normalize_text(user_input)
        formal_score = sum(1 for hint in FORMAL_HINTS if hint in text)
        friendly_score = sum(1 for hint in FRIENDLY_HINTS if hint in text)

        result = "friendly" if friendly_score > formal_score else "formal"
        log_debug(
            "classify_tone formal_score="
            f"{formal_score} friendly_score={friendly_score} output={result!r}"
        )
        return result
    except Exception:
        log_debug("classify_tone failed; defaulting to 'formal'")
        traceback.print_exc()
        return "formal"


def detect_email_metadata(
    user_input: str,
    preferred_type: str | None = None,
    preferred_tone: str | None = None,
) -> Dict[str, str]:
    """Return the final email type and tone, honoring valid user overrides."""
    try:
        log_debug(
            "detect_email_metadata input="
            f"{user_input!r} preferred_type={preferred_type!r} preferred_tone={preferred_tone!r}"
        )
        detected_type = classify_email_type(user_input) or "request"
        detected_tone = classify_tone(user_input) or "formal"

        final_type = preferred_type if preferred_type in EMAIL_TYPES else detected_type
        final_tone = preferred_tone if preferred_tone in TONES else detected_tone

        result = {
            "detected_type": final_type or "request",
            "detected_tone": final_tone or "formal",
            "final_type": final_type or "request",
            "final_tone": final_tone or "formal",
        }
        log_debug(f"detect_email_metadata output={result}")
        return result
    except Exception:
        log_debug("detect_email_metadata failed; using safe defaults")
        traceback.print_exc()
        return {
            "detected_type": "request",
            "detected_tone": "formal",
            "final_type": "request",
            "final_tone": "formal",
        }
