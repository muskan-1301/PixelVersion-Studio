"""Gemini captioning and semantic search clients."""

from __future__ import annotations
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Model Constants ──────────────────────────────────────────────────────────
GEMINI_TEXT_MODEL = "gemini-2.5-flash"
GEMINI_EMBED_MODEL = "gemini-embedding-001"

# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_image_bytes(filepath: str) -> tuple[bytes, str]:
    p = Path(filepath)
    ext = p.suffix.lower()
    mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(ext, "image/png")
    return p.read_bytes(), mime


from runtime import gemini_key
from gemini_image import edit_image


def _get_genai_client():
    from google import genai
    from google.genai import types

    return genai.Client(api_key=gemini_key(), http_options=types.HttpOptions(timeout=90_000))


def caption_image(filepath: str, provider: str = "gemini") -> str:
    """
    Uses Gemini 2.5 Flash to generate descriptive captions for image library indexing.
    """
    from google.genai import types

    client = _get_genai_client()
    img_bytes, mime = _load_image_bytes(filepath)

    response = client.models.generate_content(
        model=GEMINI_TEXT_MODEL,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime),
            "Describe this image in 2–3 sentences. Be specific about colours, objects, setting, and mood. Output plain text only.",
        ],
    )
    return response.text.strip()


def embed_text(text: str, provider: str = "gemini") -> list[float]:
    """
    Generates semantic vector embeddings for natural language search.
    """
    client = _get_genai_client()
    result = client.models.embed_content(
        model=GEMINI_EMBED_MODEL,
        contents=text,
    )
    return result.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    return dot / (norm_a * norm_b + 1e-10)
