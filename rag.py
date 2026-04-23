"""Template retrieval layer backed by ChromaDB with robust fallbacks."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List
import traceback

import chromadb
from sentence_transformers import SentenceTransformer


FALLBACK_TEMPLATES = [
    "Dear [Name], I hope you are doing well.",
    "I am writing regarding your request.",
]


TEMPLATE_DATA: List[Dict[str, str]] = [
    {
        "id": "request_formal_1",
        "type": "request",
        "tone": "formal",
        "content": (
            "Dear Professor,\n\n"
            "I hope you are doing well. I am writing to respectfully request a short extension "
            "for the upcoming deadline due to unforeseen circumstances. I would be grateful for "
            "your consideration and am happy to provide any additional context if needed.\n\n"
            "Sincerely,\n[Your Name]"
        ),
    },
    {
        "id": "request_friendly_1",
        "type": "request",
        "tone": "friendly",
        "content": (
            "Hi Team,\n\n"
            "I wanted to ask if it would be possible to move the deadline by a day or two. "
            "A little extra time would help me finish the work properly. Thanks a lot for considering it.\n\n"
            "Best,\n[Your Name]"
        ),
    },
    {
        "id": "follow_up_formal_1",
        "type": "follow_up",
        "tone": "formal",
        "content": (
            "Dear Sir/Madam,\n\n"
            "I am writing to follow up on my previous email regarding the pending update. "
            "I would appreciate any information you can share on the current status at your convenience.\n\n"
            "Kind regards,\n[Your Name]"
        ),
    },
    {
        "id": "follow_up_friendly_1",
        "type": "follow_up",
        "tone": "friendly",
        "content": (
            "Hi,\n\n"
            "Just checking in on my earlier message to see if there are any updates. "
            "Whenever you have a moment, I would love to hear back.\n\n"
            "Thanks,\n[Your Name]"
        ),
    },
    {
        "id": "complaint_formal_1",
        "type": "complaint",
        "tone": "formal",
        "content": (
            "Dear Support Team,\n\n"
            "I am writing to formally raise a concern regarding the service I received. "
            "The issue has caused significant inconvenience, and I kindly request a prompt resolution.\n\n"
            "Sincerely,\n[Your Name]"
        ),
    },
    {
        "id": "complaint_friendly_1",
        "type": "complaint",
        "tone": "friendly",
        "content": (
            "Hi Support,\n\n"
            "I wanted to let you know about a problem I ran into with my recent experience. "
            "I would appreciate your help in sorting it out soon.\n\n"
            "Best,\n[Your Name]"
        ),
    },
    {
        "id": "invitation_formal_1",
        "type": "invitation",
        "tone": "formal",
        "content": (
            "Dear Colleague,\n\n"
            "You are cordially invited to attend our upcoming event. "
            "Your presence would be greatly valued, and I hope you will be able to join us.\n\n"
            "Warm regards,\n[Your Name]"
        ),
    },
    {
        "id": "invitation_friendly_1",
        "type": "invitation",
        "tone": "friendly",
        "content": (
            "Hi,\n\n"
            "I would love to invite you to our upcoming event. "
            "It would be great to have you there, and I hope you can make it.\n\n"
            "Cheers,\n[Your Name]"
        ),
    },
    {
        "id": "apology_formal_1",
        "type": "apology",
        "tone": "formal",
        "content": (
            "Dear [Recipient],\n\n"
            "Please accept my sincere apologies for the inconvenience caused. "
            "I regret the situation and appreciate your patience while I work to address it properly.\n\n"
            "Respectfully,\n[Your Name]"
        ),
    },
    {
        "id": "apology_friendly_1",
        "type": "apology",
        "tone": "friendly",
        "content": (
            "Hi,\n\n"
            "I am really sorry about what happened. "
            "I appreciate your understanding, and I will do my best to make things right.\n\n"
            "Thanks,\n[Your Name]"
        ),
    },
]


def log_debug(message: str) -> None:
    """Print consistent debug messages."""
    print(f"[rag] {message}")


def get_fallback_templates(email_type: str, tone: str, top_k: int = 2) -> List[str]:
    """Return template fallbacks matching the requested type and tone when possible."""
    matching = [
        item["content"]
        for item in TEMPLATE_DATA
        if item["type"] == email_type and item["tone"] == tone
    ]
    if not matching:
        matching = [
            item["content"] for item in TEMPLATE_DATA if item["type"] == email_type
        ]
    if not matching:
        matching = FALLBACK_TEMPLATES[:]
    while len(matching) < top_k:
        matching.extend(FALLBACK_TEMPLATES)
    result = matching[:top_k]
    log_debug(f"get_fallback_templates output_count={len(result)}")
    return result


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the sentence-transformer model once."""
    log_debug("Loading embedding model all-MiniLM-L6-v2")
    return SentenceTransformer("all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def get_collection():
    """Create and populate the Chroma collection once per process."""
    log_debug("Initializing Chroma collection")
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="email_templates")

    if collection.count() == 0:
        log_debug("Collection empty; adding template embeddings")
        embedder = get_embedding_model()
        documents = [item["content"] for item in TEMPLATE_DATA]
        embeddings = embedder.encode(documents).tolist()
        collection.add(
            ids=[item["id"] for item in TEMPLATE_DATA],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {"type": item["type"], "tone": item["tone"]}
                for item in TEMPLATE_DATA
            ],
        )
    log_debug(f"Collection ready with count={collection.count()}")
    return collection


def retrieve_templates(
    user_input: str,
    email_type: str,
    tone: str,
    top_k: int = 2,
) -> List[str]:
    """Retrieve top matching templates and always return a list of strings."""
    email_type = email_type or "request"
    tone = tone or "formal"
    log_debug(
        f"retrieve_templates input={user_input!r} email_type={email_type!r} tone={tone!r} top_k={top_k}"
    )

    try:
        embedder = get_embedding_model()
        collection = get_collection()
        query_embedding = embedder.encode([user_input or "professional email"])[0].tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"$and": [{"type": email_type}, {"tone": tone}]},
        )
        documents = results.get("documents", [[]])[0]
        cleaned_documents = [doc for doc in documents if isinstance(doc, str) and doc.strip()]

        if cleaned_documents:
            log_debug(
                f"retrieve_templates chroma_results_count={len(cleaned_documents)} output={cleaned_documents}"
            )
            return cleaned_documents[:top_k]

        log_debug("retrieve_templates received empty Chroma results; using fallback")
        return get_fallback_templates(email_type, tone, top_k=top_k)
    except Exception:
        log_debug("retrieve_templates failed; using fallback templates")
        traceback.print_exc()
        return get_fallback_templates(email_type, tone, top_k=top_k)
