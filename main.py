"""Stable Gradio UI for the Smart Email Auto-Drafter project."""

from __future__ import annotations

from typing import Tuple
import traceback

import gradio as gr

from agent import EMAIL_TYPES, TONES, detect_email_metadata
from generator import generate_email
from rag import retrieve_templates


TYPE_CHOICES = ["auto", *EMAIL_TYPES]
TONE_CHOICES = ["auto", *TONES]

CUSTOM_CSS = """
body {
    background:
        radial-gradient(circle at top left, rgba(173, 190, 255, 0.55), transparent 30%),
        radial-gradient(circle at top right, rgba(218, 182, 255, 0.45), transparent 28%),
        linear-gradient(180deg, #eef4ff 0%, #f8f4ff 100%);
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 36px 20px 56px !important;
}

#app-shell {
    padding: 8px;
}

#hero {
    text-align: center;
    margin-bottom: 20px;
}

#hero h1 {
    margin: 0;
    font-size: 2.5rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #1b2559;
}

#hero p {
    margin: 10px 0 0;
    color: #56607a;
    font-size: 1.04rem;
}

.app-card {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.7);
    border-radius: 28px;
    box-shadow: 0 22px 60px rgba(73, 88, 143, 0.16);
    padding: 26px;
}

.section-card {
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(246, 248, 255, 0.95));
    border: 1px solid rgba(214, 221, 255, 0.95);
    border-radius: 22px;
    box-shadow: 0 10px 30px rgba(89, 98, 147, 0.08);
    padding: 18px 18px 8px;
}

.section-title {
    font-size: 1rem;
    font-weight: 700;
    color: #24305e;
    margin: 0 0 14px;
}

.section-subtitle {
    margin: -6px 0 14px;
    color: #67718d;
    font-size: 0.95rem;
}

#primary-action {
    min-width: 260px;
    border: none !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    box-shadow: 0 14px 28px rgba(99, 102, 241, 0.28);
    font-size: 1rem !important;
    font-weight: 700 !important;
}

#primary-action:hover {
    filter: brightness(1.03);
}

.status-pill {
    text-align: center;
    padding: 10px 14px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.10);
    color: #3842b5;
    font-weight: 600;
    margin: 6px auto 0;
    max-width: 460px;
}

.status-error {
    background: rgba(239, 68, 68, 0.10);
    color: #b42318;
}

.footer-note {
    text-align: center;
    color: #6a748d;
    font-size: 0.95rem;
    margin-top: 18px;
}

#output-email textarea {
    min-height: 360px !important;
}
"""


def log_debug(message: str) -> None:
    """Print consistent debug messages."""
    print(f"[main] {message}")


def build_status_message(message: str, is_error: bool = False) -> str:
    """Return a styled status pill for the UI."""
    class_name = "status-pill status-error" if is_error else "status-pill"
    return f"<div class='{class_name}'>{message}</div>"


def run_pipeline(
    user_description: str,
    selected_type: str,
    selected_tone: str,
) -> Tuple[str, str, str, str]:
    """Execute the full email drafting pipeline with robust error handling."""
    log_debug(
        f"run_pipeline input={user_description!r} selected_type={selected_type!r} selected_tone={selected_tone!r}"
    )

    if not user_description or not user_description.strip():
        message = "Please enter a short email description."
        return "", "request", "formal", build_status_message(message, is_error=True)

    try:
        metadata = detect_email_metadata(
            user_description,
            preferred_type=None if selected_type == "auto" else selected_type,
            preferred_tone=None if selected_tone == "auto" else selected_tone,
        )
        email_type = metadata.get("final_type") or "request"
        tone = metadata.get("final_tone") or "formal"
        log_debug(f"run_pipeline classified email_type={email_type!r} tone={tone!r}")

        templates = retrieve_templates(
            user_input=user_description,
            email_type=email_type,
            tone=tone,
            top_k=2,
        )
        if not templates:
            log_debug("run_pipeline retrieve_templates returned empty list")
            templates = [
                "Dear [Name], I hope you are doing well.",
                "I am writing regarding your request.",
            ]
        log_debug(f"run_pipeline retrieved_templates={templates}")

        email = generate_email(
            user_input=user_description,
            email_type=email_type,
            tone=tone,
            templates=templates,
        )
        if not email or not email.strip():
            log_debug("run_pipeline generate_email returned empty output; retrying once")
            email = generate_email(
                user_input=user_description,
                email_type=email_type,
                tone=tone,
                templates=templates,
            )

        if not email or not email.strip():
            raise RuntimeError("Email generation returned empty output after retry.")

        status_message = build_status_message(
            "Generated successfully. Review the draft and edit any details before sending."
        )
        log_debug(
            f"run_pipeline output email_length={len(email)} email_type={email_type!r} tone={tone!r}"
        )
        return email, email_type, tone, status_message
    except Exception as exc:
        log_debug(f"run_pipeline failed with error={exc!r}")
        traceback.print_exc()
        error_message = f"Error: {exc}"
        return (
            error_message,
            "request",
            "formal",
            build_status_message(error_message, is_error=True),
        )


def build_interface() -> gr.Blocks:
    """Create the Gradio UI using stable theme APIs."""
    theme = gr.themes.Soft()

    with gr.Blocks(
        title="Smart Email Auto-Drafter",
        theme=theme,
        css=CUSTOM_CSS,
    ) as demo:
        with gr.Column(elem_id="app-shell"):
            gr.Markdown(
                """
                <div id="hero">
                    <h1>Smart Email Auto-Drafter</h1>
                    <p>Generate professional emails instantly using AI</p>
                </div>
                """
            )

            with gr.Column(elem_classes=["app-card"]):
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Column(elem_classes=["section-card"]):
                            gr.Markdown(
                                """
                                <div class="section-title">Input Section</div>
                                <div class="section-subtitle">
                                    Describe the email you want in plain language. The AI will classify,
                                    retrieve relevant examples, and draft the final email for you.
                                </div>
                                """
                            )
                            description = gr.Textbox(
                                label="Email Request",
                                placeholder="e.g. Ask my professor for a deadline extension",
                                lines=7,
                            )

                        with gr.Column(elem_classes=["section-card"]):
                            gr.Markdown(
                                """
                                <div class="section-title">Options Section</div>
                                <div class="section-subtitle">
                                    Keep settings on auto for AI detection, or override them manually.
                                </div>
                                """
                            )
                            with gr.Row():
                                email_type = gr.Dropdown(
                                    choices=TYPE_CHOICES,
                                    value="auto",
                                    label="Email Type",
                                )
                                tone = gr.Dropdown(
                                    choices=TONE_CHOICES,
                                    value="auto",
                                    label="Tone",
                                )

                            with gr.Row():
                                generate_button = gr.Button(
                                    "Generate Email",
                                    variant="primary",
                                    elem_id="primary-action",
                                )

                            status_message = gr.Markdown(
                                build_status_message("Ready to generate a polished email draft.")
                            )

                    with gr.Column(scale=6):
                        with gr.Column(elem_classes=["section-card"]):
                            gr.Markdown(
                                """
                                <div class="section-title">Output Section</div>
                                <div class="section-subtitle">
                                    Your AI-generated draft appears here in a clean editor-style panel.
                                </div>
                                """
                            )
                            output_email = gr.Textbox(
                                label="Generated Email",
                                lines=16,
                                elem_id="output-email",
                                placeholder="Your generated email will appear here...",
                            )
                            with gr.Row():
                                detected_type = gr.Textbox(label="Detected Type")
                                detected_tone = gr.Textbox(label="Detected Tone")

                with gr.Column(elem_classes=["section-card"]):
                    gr.Markdown(
                        """
                        <div class="section-title">Examples</div>
                        <div class="section-subtitle">
                            Click any example to instantly populate the app with realistic use cases.
                        </div>
                        """
                    )
                    gr.Examples(
                        examples=[
                            [
                                "Ask my professor for a deadline extension on my assignment due to illness.",
                                "auto",
                                "auto",
                            ],
                            [
                                "Write a polite complaint to customer support about a damaged product I received.",
                                "complaint",
                                "formal",
                            ],
                            [
                                "Invite my teammates to a casual dinner after our project submission.",
                                "invitation",
                                "friendly",
                            ],
                            [
                                "Follow up with HR about my interview result from last week.",
                                "follow_up",
                                "formal",
                            ],
                        ],
                        inputs=[description, email_type, tone],
                    )

                gr.Markdown(
                    "<div class='footer-note'>Built with Generative AI</div>"
                )

        generate_button.click(
            fn=run_pipeline,
            inputs=[description, email_type, tone],
            outputs=[output_email, detected_type, detected_tone, status_message],
        )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch()
