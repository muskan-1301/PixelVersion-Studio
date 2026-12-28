"""Gemini captioning, embeddings, and source-image editing."""

from __future__ import annotations
import base64
import io
from pathlib import Path

import requests
from PIL import Image, ImageOps
from dotenv import load_dotenv

load_dotenv()

# ── Model Constants ──────────────────────────────────────────────────────────
GEMINI_TEXT_MODEL = "gemini-2.5-flash"
GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image"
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


class GeminiEditError(RuntimeError):
    """A failure that can be explained safely in the editor."""


def edit_image(filepath: str, prompt: str, provider: str = "gemini") -> Image.Image:
    """Edit the selected source image directly with Gemini."""
    # Correct camera orientation and keep the inline request within a usable size.
    buffer = io.BytesIO()
    with Image.open(filepath) as original:
        image = ImageOps.exif_transpose(original)
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
            image.convert("RGBA").save(buffer, format="PNG")
            mime_type = "image/png"
        else:
            image.convert("RGB").save(buffer, format="JPEG", quality=93)
            mime_type = "image/jpeg"

    instruction = (
        "Edit the supplied image in place. Keep its main subject, composition, viewpoint, "
        "and framing. Preserve details outside the requested change. For a style change, "
        "render the same scene in that style. Return the edited image.\n\n"
        f"Requested edit: {prompt.strip()}"
    )
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_IMAGE_MODEL}:generateContent",
            headers={"x-goog-api-key": gemini_key()},
            json={
                "contents": [{"parts": [
                    {"inlineData": {"mimeType": mime_type, "data": base64.b64encode(buffer.getvalue()).decode("ascii")}},
                    {"text": instruction},
                ]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            },
            timeout=(15, 90),
            allow_redirects=False,
        )
    except requests.Timeout as error:
        raise GeminiEditError("Gemini took too long to respond. Try again or use Quick edit.") from error
    except requests.RequestException as error:
        raise GeminiEditError("The connection to Google failed. Try again or use Quick edit.") from error

    try:
        body = response.json()
    except ValueError as error:
        raise GeminiEditError(f"Google returned an unreadable response (HTTP {response.status_code}).") from error

    if not response.ok:
        provider_error = body.get("error", {})
        message = str(provider_error.get("message", "")).lower()
        if response.status_code == 400 and "api key not valid" in message:
            raise GeminiEditError("Google rejected this Gemini API key. Replace it in the sidebar.")
        messages = {
            400: "Gemini rejected the request. Check the key and image or try a shorter instruction.",
            401: "Gemini could not authenticate your API key.",
            403: "This Gemini project lacks access to image editing. Check model access and billing in AI Studio.",
            404: "The Gemini image model is unavailable for this API project.",
            429: "Gemini’s image quota was reached. Check the project’s quota and billing, or try again later.",
        }
        raise GeminiEditError(messages.get(response.status_code, f"Google returned HTTP {response.status_code}."))

    for candidate in body.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            encoded = (part.get("inlineData") or {}).get("data")
            if part.get("thought") or not encoded:
                continue
            try:
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as result:
                    return result.convert("RGBA" if "A" in result.getbands() else "RGB")
            except (OSError, ValueError) as error:
                raise GeminiEditError("Gemini returned an image that could not be opened. Try again.") from error
    raise GeminiEditError("Gemini returned no edited image. Try a more specific instruction.")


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
