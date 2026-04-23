"""Prompt construction, local generation, and output validation for emails."""

from __future__ import annotations

import re
import traceback
from functools import lru_cache
from typing import List

from transformers import pipeline


DEFAULT_TEMPLATE_TEXT = [
    "Dear [Name], I hope you are doing well. I am writing regarding an important matter and would appreciate your consideration. Thank you for your time.\n\nSincerely,\n[Your Name]",
    "Hi [Name], I hope you are doing well. I wanted to reach out about a request and share the details clearly. Please let me know if you need any additional information.\n\nBest,\n[Your Name]",
    "Dear [Recipient], I am contacting you to communicate this matter in a clear and professional way. I appreciate your time and understanding, and I look forward to your response.\n\nRegards,\n[Your Name]",
]


def log_debug(message: str) -> None:
    """Print consistent debug messages."""
    print(f"[generator] {message}")


@lru_cache(maxsize=1)
def get_generator():
    """Load the local chat-style generation pipeline once."""
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    log_debug(f"Loading local text generation model {model_name}")
    return pipeline("text-generation", model=model_name)


def build_prompt(
    user_input: str,
    email_type: str,
    tone: str,
    templates: List[str],
) -> str:
    """Create a short, focused prompt for TinyLlama."""

    prompt = f"""<|system|>
You are an email writing assistant. Write short professional emails only.
<|user|>
Write a {tone} {email_type} email. Request: {user_input}
<|assistant|>
Dear"""

    log_debug(f"build_prompt output_length={len(prompt)}")
    return prompt



def cleanup_email_text(email_text: str) -> str:
    """Normalize spacing and remove simple bullet leftovers."""
    cleaned = (email_text or "").strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned_lines = []
    for line in cleaned.split("\n"):
        if line.strip().startswith("-"):
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def ensure_email_structure(email_text: str, tone: str) -> str:
    """Apply light post-processing so the result looks like a valid email."""
    cleaned = cleanup_email_text(email_text)
    if not cleaned:
        return ""

    if not cleaned.lower().startswith(("dear", "hi", "hello")):
        greeting = "Dear Recipient," if tone == "formal" else "Hi there,"
        cleaned = f"{greeting}\n\n{cleaned}"

    if not re.search(
        r"\n\s*(sincerely|best|kind regards|warm regards|thanks|regards)",
        cleaned,
        re.I,
    ):
        closing = "Sincerely,\n[Your Name]" if tone == "formal" else "Best,\n[Your Name]"
        cleaned = f"{cleaned}\n\n{closing}"

    return cleaned.strip()


def extract_completion(full_text: str, prompt: str) -> str:
    """Strip the echoed prompt from text-generation output."""
    if not full_text:
        return ""
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    assistant_tag = "<|assistant|>"
    if assistant_tag in full_text:
        return full_text.split(assistant_tag, 1)[-1].strip()
    return full_text.strip()


def generate_email(
    user_input: str,
    email_type: str,
    tone: str,
    templates: List[str],
) -> str:
    """Generate and validate the final email text using an instruction-following model."""
    email_type = email_type or "request"
    tone = tone or "formal"
    safe_templates = [template for template in templates if isinstance(template, str) and template.strip()]
    while len(safe_templates) < 3:
        safe_templates.append(DEFAULT_TEMPLATE_TEXT[len(safe_templates) % len(DEFAULT_TEMPLATE_TEXT)])

    log_debug(
        f"generate_email input={user_input!r} email_type={email_type!r} tone={tone!r} "
        f"templates_count={len(safe_templates)}"
    )

    prompt = build_prompt(user_input, email_type, tone, safe_templates[:3])
    generator = get_generator()

    try:
        result = generator(
            prompt,
            max_new_tokens=300,
            temperature=0.8,
            do_sample=True,
        )
        output = result[0]["generated_text"]
        log_debug(f"generate_email raw_output={output!r}")
        completion = extract_completion(output, prompt)
        final_output = ensure_email_structure(completion, tone)
        log_debug(f"generate_email final_output={final_output!r}")
        return final_output or completion or output
    except Exception as exc:
        log_debug(f"generate_email failed with error={exc!r}")
        traceback.print_exc()
        return f"LLM generation failed: {exc}"
