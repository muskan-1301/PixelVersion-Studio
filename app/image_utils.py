"""
image_utils.py — File I/O helpers (save, thumbnail, UUID paths).
Enhanced for Week 3 with metadata extraction.
"""

from __future__ import annotations
import io
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image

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
    """
    Persist a Streamlit UploadedFile.
    Returns (image_id, filepath, thumbnail_path, metadata_dict).
    """
    _ensure_dirs()
    image_id = str(uuid.uuid4())
    suffix = Path(uploaded_file.name).suffix.lower() or ".png"
    dest = (data_root() / "images") / f"{image_id}{suffix}"

    img_bytes = uploaded_file.read()
    dest.write_bytes(img_bytes)

    # Extract metadata
    try:
        img = Image.open(str(dest))
        width, height = img.size
    except Exception:
        width, height = None, None

    file_size = dest.stat().st_size

    thumb_path = make_thumbnail(str(dest), image_id, prefix="orig")
    metadata = {"width": width, "height": height, "file_size": file_size}
    return image_id, str(dest), thumb_path, metadata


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
