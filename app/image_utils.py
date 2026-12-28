"""
image_utils.py — File I/O helpers (save, thumbnail, UUID paths).
Enhanced for Week 3 with metadata extraction.
"""

from __future__ import annotations
import io
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from runtime import DEFAULT_DATA, data_root
THUMB_SIZE = (256, 256)


def media_path(stored_path: str | None) -> str | None:
    """Find a managed asset after moving the library or opening it on another OS."""
    if not stored_path:
        return stored_path
    path = Path(stored_path.replace("\\", "/"))
    if path.parent.name in {"images", "versions", "thumbnails"}:
        local_path = data_root() / path.parent.name / path.name
        if local_path.is_file():
            return str(local_path)
    if data_root() != DEFAULT_DATA:
        return None
    return str(path)


def _ensure_dirs() -> None:
    for d in ((data_root() / "images"), (data_root() / "versions"), (data_root() / "thumbnails")):
        d.mkdir(parents=True, exist_ok=True)


def save_uploaded_image(uploaded_file) -> tuple[str, str, str, dict]:
    """Validate an upload before writing its image and thumbnail."""
    contents = uploaded_file.getvalue()
    if len(contents) > 20 * 1024 * 1024:
        raise ValueError("This photo is over 20 MB. Choose a smaller file.")
    suffix = Path(uploaded_file.name).suffix.lower()
    file_data = contents
    try:
        if suffix in {".heic", ".heif"}:
            from pillow_heif import register_heif_opener

            register_heif_opener()

        with Image.open(io.BytesIO(contents)) as source:
            if source.width * source.height > 50_000_000:
                raise ValueError("This photo is over 50 megapixels. Reduce its dimensions and try again.")
            if source.format not in {"PNG", "JPEG", "WEBP", "HEIF"}:
                raise ValueError("Choose a PNG, JPG, WebP, or HEIC photo.")
            photo = ImageOps.exif_transpose(source)
            width, height = photo.size
            if source.format == "HEIF":
                converted = io.BytesIO()
                photo.convert("RGB").save(converted, format="JPEG", quality=95)
                file_data = converted.getvalue()
                suffix = ".jpg"
            else:
                suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[source.format]
            thumbnail = photo.convert("RGB")
            thumbnail.thumbnail(THUMB_SIZE)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("This image could not be opened. Choose a valid PNG, JPG, WebP, or HEIC photo.") from error

    _ensure_dirs()
    image_id = str(uuid.uuid4())
    dest = data_root() / "images" / f"{image_id}{suffix}"
    thumb_path = data_root() / "thumbnails" / f"orig_{image_id}.jpg"
    try:
        dest.write_bytes(file_data)
        thumbnail.save(thumb_path, format="JPEG", quality=80)
    except OSError:
        dest.unlink(missing_ok=True)
        thumb_path.unlink(missing_ok=True)
        raise

    return image_id, str(dest), str(thumb_path), {
        "width": width, "height": height, "file_size": len(file_data),
    }


def save_pil_image(img: Image.Image, image_id: str, version_num: int) -> tuple[str, str]:
    """Save an edited PIL image as a new version."""
    _ensure_dirs()
    dest = (data_root() / "versions") / f"{image_id}_v{version_num:03d}.png"
    img.save(str(dest), format="PNG")
    thumb_path = make_thumbnail(str(dest), image_id, prefix=f"v{version_num:03d}")
    return str(dest), thumb_path


def make_thumbnail(filepath: str, image_id: str, prefix: str = "thumb") -> str:
    _ensure_dirs()
    img = Image.open(filepath).convert("RGB")
    img.thumbnail(THUMB_SIZE)
    thumb_path = (data_root() / "thumbnails") / f"{prefix}_{image_id}.jpg"
    img.save(str(thumb_path), format="JPEG", quality=80)
    return str(thumb_path)


def load_image(filepath: str) -> Image.Image:
    return Image.open(filepath).convert("RGB")


def timestamp_now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def human_filesize(size_bytes: int) -> str:
    if not size_bytes:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes/1024:.1f} KB"
    return f"{size_bytes/1024**2:.1f} MB"
