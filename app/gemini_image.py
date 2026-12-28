"""Submit source-image edits to the Gemini HTTP API."""

from __future__ import annotations

import base64
import io

import requests
from PIL import Image, ImageOps

from runtime import gemini_key

GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image"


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

