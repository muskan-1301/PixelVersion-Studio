"""
main.py — AI-Powered Image Editing Platform
Week 3: Image Search + Backend Enhancements

New in Week 3:
  - Dedicated 🔍 Search page with relevance score bars
  - Bulk Re-Index: generate embeddings for all images at once
  - Library Stats dashboard (images, indexed, edits, searches)
  - Enhanced DB: tags, dimensions, file size, search history
  - Error boundaries with friendly messages
"""

from __future__ import annotations
import io
import json
import os
import sqlite3
import sys
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "app"))
load_dotenv(ROOT / ".env")

from database import (
    init_db,
    insert_image,
    update_image_caption,
    insert_version,
    log_search,
    get_all_images,
    get_images_without_embeddings,
    get_image,
    get_versions,
    next_version_num,
    delete_image,
    get_search_history,
    get_library_stats,
    update_image_tags,
)
from image_utils import (
    media_path,
    save_uploaded_image,
    save_pil_image,
    timestamp_now,
    human_filesize,
)
from ai_clients import caption_image, embed_text, cosine_similarity
from gemini_image import GEMINI_IMAGE_MODEL, GeminiEditError, edit_image
from runtime import gemini_key

# ── Initialise DB (with Week 3 migration) ────────────────────────────────────
init_db()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PixelVersion Studio",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
section[data-testid="stSidebar"] { background: #1a1d27; }

.section-header {
    font-size: 1.1rem; font-weight: 600; color: #c9d1e9;
    border-left: 3px solid #7c6af0; padding-left: 10px;
    margin: 16px 0 10px;
}
.img-caption {
    font-size: 0.75rem; color: #9fa8c0; margin-top: 4px;
    overflow: hidden; display: -webkit-box;
    -webkit-line-clamp: 2; -webkit-box-orient: vertical;
}
.stat-card {
    background: #1e2130; border-radius: 10px; padding: 14px;
    text-align: center; margin-bottom: 8px;
}
.stat-num { font-size: 2rem; font-weight: 700; color: #7c6af0; }
.stat-label { font-size: 0.75rem; color: #9fa8c0; margin-top: 2px; }
.score-bar-wrap { background: #1e2130; border-radius: 6px; height: 8px; margin: 4px 0; }
.score-bar { background: linear-gradient(90deg, #7c6af0, #a78bfa); border-radius: 6px; height: 8px; }
.search-result-card {
    background: #1e2130; border-radius: 12px; padding: 12px;
    margin-bottom: 10px; border: 1px solid #2d3148;
}
.match-badge {
    display: inline-block; padding: 2px 10px;
    border-radius: 20px; font-size: 0.72rem; font-weight: 600;
    background: #312e81; color: #c4b5fd;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

if image_id := st.session_state.pop("pending_editor_photo", None):
    st.session_state["selected_image_id"] = image_id
    st.session_state["editor_photo"] = image_id
    st.session_state["navigation"] = "✏️ Edit Image"

with st.sidebar:
    st.title("🎨 PixelVersion Studio")
    st.caption("Photo editing and version history")
    st.divider()

    st.markdown("### ⚙️ AI Engine")
    gem_ok = bool(gemini_key())
    st.caption("Gemini API key added" if gem_ok else "Gemini is optional. Quick edits are available without a key.")

    if "_pixel_gemini_key" in st.session_state and st.button("Change API key"):
        st.session_state.pop("_pixel_gemini_key", None)
        st.session_state.pop("generated_preview", None)
        st.rerun()

    if not gem_ok:
        k = st.text_input("Enter Gemini API key", type="password")
        if k:
            st.session_state["_pixel_gemini_key"] = k
            st.rerun()

    st.divider()

    # Library stats in sidebar
    try:
        stats = get_library_stats()
        st.markdown("### 📊 Library Stats")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""<div class='stat-card'>
                <div class='stat-num'>{stats['total_images']}</div>
                <div class='stat-label'>Images</div></div>""", unsafe_allow_html=True)
            st.markdown(f"""<div class='stat-card'>
                <div class='stat-num'>{stats['total_edits']}</div>
                <div class='stat-label'>Edits</div></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class='stat-card'>
                <div class='stat-num'>{stats['indexed_images']}</div>
                <div class='stat-label'>Indexed</div></div>""", unsafe_allow_html=True)
            st.markdown(f"""<div class='stat-card'>
                <div class='stat-num'>{stats['total_searches']}</div>
                <div class='stat-label'>Searches</div></div>""", unsafe_allow_html=True)
    except Exception:
        pass

    st.divider()
    st.markdown("### 📂 Navigate")
    page = st.radio(
        "Go to",
        ["📚 Image Library", "🔍 Search", "✏️ Edit Image"],
        index=2 if "_pixel_data_root" in st.session_state else 0,
        key="navigation",
        label_visibility="collapsed",
    )
    st.divider()
    if "_pixel_data_root" in st.session_state:
        st.caption("Hosted demo. Uploads and edits are private to this session and reset when it ends.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: IMAGE LIBRARY
# ══════════════════════════════════════════════════════════════════════════════

def upload_photo():
    if notice := st.session_state.pop("upload_notice", None):
        name, caption_skipped = notice
        st.success(f"Added {name} to your library.")
        if caption_skipped:
            st.caption("The photo was saved. Gemini captioning was unavailable.")

    step = st.session_state.get("upload_step", 0)
    with st.container(border=True):
        st.subheader("Add a photo")
        uploaded = st.file_uploader(
            "Choose or drop a photo", type=["png", "jpg", "jpeg", "webp", "heic", "heif"],
            key=f"photo_upload_{step}", help="PNG, JPG, WebP, or iPhone HEIC. Up to 20 MB.",
        )
        auto_caption = bool(gemini_key()) and st.checkbox("Caption and index with Gemini")
        if not st.button("Add and open in editor", key="add_photo", type="primary",
                         disabled=uploaded is None):
            return
        try:
            image_id, filepath, thumbnail, metadata = save_uploaded_image(uploaded)
        except ValueError as error:
            st.error(str(error))
            return
        except OSError:
            st.error("The photo could not be saved. Try uploading it again.")
            return

        try:
            insert_image({
                "id": image_id,
                "filename": uploaded.name,
                "filepath": filepath,
                "thumbnail": thumbnail,
                "uploaded_at": timestamp_now(),
                **metadata,
            })
        except sqlite3.Error:
            Path(filepath).unlink(missing_ok=True)
            Path(thumbnail).unlink(missing_ok=True)
            st.error("The library could not save the photo. Try uploading it again.")
            return

        caption_skipped = False
        if auto_caption:
            try:
                with st.spinner("Captioning with Gemini…"):
                    caption = caption_image(filepath, "gemini")
                    embedding = embed_text(caption, "gemini")
                    update_image_caption(image_id, caption, json.dumps(embedding), "gemini")
            except Exception:
                caption_skipped = True

        st.session_state["upload_step"] = step + 1
        st.session_state["upload_notice"] = (uploaded.name, caption_skipped)
        st.session_state["pending_editor_photo"] = image_id
        st.rerun()


def page_library():
    st.header("📚 Image Library")

    # ── Bulk Re-Index ─────────────────────────────────────────────────────────
    unindexed = get_images_without_embeddings()
    if unindexed and gemini_key():
        st.warning(f"⚠️ **{len(unindexed)} image(s)** are not indexed yet — they won't appear in search results.")
        if st.button(f"🔄 Bulk Re-Index {len(unindexed)} Image(s) with Gemini", type="primary"):
            progress = st.progress(0, text="Starting...")
            success_count = 0
            for i, img in enumerate(unindexed):
                try:
                    progress.progress((i) / len(unindexed), text=f"Indexing {img['filename']}...")
                    cap = caption_image(media_path(img["filepath"]), "gemini")
                    emb = embed_text(cap, "gemini")
                    update_image_caption(img["id"], cap, json.dumps(emb), "gemini")
                    success_count += 1
                except Exception as e:
                    st.warning(f"⚠️ Skipped {img['filename']}: {e}")
            progress.empty()
            st.success(f"✅ Successfully indexed {success_count}/{len(unindexed)} images!")
            st.rerun()

    st.divider()

    # ── Image Grid ────────────────────────────────────────────────────────────
    all_images = get_all_images()
    if not all_images:
        st.info("No images yet. Upload one above! 👆")
        return

    st.markdown(f"<div class='section-header'>🖼️ {len(all_images)} Image(s)</div>", unsafe_allow_html=True)

    cols = st.columns(4)
    for i, img_row in enumerate(all_images):
        with cols[i % 4]:
            thumb = media_path(img_row["thumbnail"])
            if thumb and Path(thumb).exists():
                st.image(thumb, width="stretch")
            elif Path(media_path(img_row["filepath"])).exists():
                st.image(media_path(img_row["filepath"]), width="stretch")

            caption_text = img_row["caption"] or "*(not captioned)*"
            st.markdown(f"<div class='img-caption'>{caption_text[:100]}</div>", unsafe_allow_html=True)

            # Metadata badges
            meta_parts = [f"📅 {img_row['uploaded_at'][:10]}"]
            if img_row["width"]:
                meta_parts.append(f"📐 {img_row['width']}×{img_row['height']}")
            if img_row["file_size"]:
                meta_parts.append(human_filesize(img_row["file_size"]))
            indexed_icon = "🟢" if img_row["embedding"] else "🔴"
            meta_parts.append(f"{indexed_icon} {'Indexed' if img_row['embedding'] else 'Not indexed'}")
            st.caption(" · ".join(meta_parts))

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                st.button("✏️ Edit", key=f"edit_{img_row['id']}", width="stretch",
                          on_click=open_editor, args=(img_row["id"],))
            with bcol2:
                if st.button("🗑️", key=f"del_{img_row['id']}", width="stretch", help="Delete image"):
                    for path in [media_path(img_row["filepath"]), media_path(img_row["thumbnail"])]:
                        if path and Path(path).exists():
                            Path(path).unlink(missing_ok=True)
                    for v in get_versions(img_row["id"]):
                        for vp in [media_path(v["filepath"]), media_path(v["thumbnail"])]:
                            if vp and Path(vp).exists():
                                Path(vp).unlink(missing_ok=True)
                    delete_image(img_row["id"])
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SEARCH  (New in Week 3)
# ══════════════════════════════════════════════════════════════════════════════

def page_search():
    st.header("🔍 Natural Language Image Search")
    st.caption("Search your image library using plain English — powered by Gemini semantic embeddings.")

    all_images = get_all_images()
    indexed = [img for img in all_images if img["embedding"]]

    # Index coverage banner
    total = len(all_images)
    idx_count = len(indexed)
    if total == 0:
        st.info("No images in your library yet. Upload some in the 📚 Image Library page.")
        return

    cover_pct = int((idx_count / total) * 100) if total > 0 else 0
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Images", total)
    col_b.metric("Search-Indexed", idx_count)
    col_c.metric("Coverage", f"{cover_pct}%")

    if idx_count < total:
        st.warning(f"⚠️ {total - idx_count} image(s) are not indexed. Go to **📚 Image Library → Bulk Re-Index** to include them in search.")

    st.divider()

    # Search bar
    search_q = st.text_input(
        "🔍 Describe what you're looking for",
        placeholder='e.g. "sunset with orange sky", "water filtration system", "people smiling outdoors"...',
        key="search_query",
    )

    col_s1, col_s2, col_s3 = st.columns([2, 1, 1])
    with col_s1:
        threshold = st.slider("Minimum match score", min_value=0, max_value=100,
                              value=20, step=5, format="%d%%",
                              help="Only show results with at least this similarity score")
    with col_s2:
        max_results = st.selectbox("Max results", [5, 10, 20, "All"], index=1)
    with col_s3:
        do_search = st.button("🔍 Search", type="primary", width="stretch",
                              disabled=not search_q.strip())

    # Search execution
    if search_q.strip() and do_search:
        with st.spinner("🤖 Gemini is computing semantic similarity..."):
            try:
                q_emb = embed_text(search_q.strip(), "gemini")
                scored = []
                for img in indexed:
                    try:
                        img_emb = json.loads(img["embedding"])
                        score = cosine_similarity(q_emb, img_emb)
                        scored.append((score, img))
                    except Exception:
                        pass

                scored.sort(key=lambda x: x[0], reverse=True)
                thresh_float = threshold / 100.0
                results = [(s, img) for s, img in scored if s >= thresh_float]

                if max_results != "All":
                    results = results[:int(max_results)]

                # Log search
                log_search(
                    str(uuid.uuid4()),
                    search_q.strip(),
                    len(results),
                    scored[0][0] if scored else 0.0,
                    timestamp_now(),
                )

                st.subheader(f'{len(results)} result(s) for "{search_q}"')

                if not results:
                    st.warning("No images matched that description above the threshold. Try lowering the minimum match score or rephrasing.")
                else:
                    for score, img_row in results:
                        pct = int(score * 100)
                        bar_width = max(4, pct)

                        with st.container():
                            st.markdown("<div class='search-result-card'>", unsafe_allow_html=True)
                            r_col1, r_col2 = st.columns([1, 3])

                            with r_col1:
                                thumb = media_path(img_row["thumbnail"])
                                if thumb and Path(thumb).exists():
                                    st.image(thumb, width="stretch")
                                elif Path(media_path(img_row["filepath"])).exists():
                                    st.image(media_path(img_row["filepath"]), width="stretch")

                            with r_col2:
                                st.markdown(
                                    f"**{img_row['filename']}**  "
                                    f"<span class='match-badge'>Match: {pct}%</span>",
                                    unsafe_allow_html=True,
                                )
                                # Score bar
                                st.markdown(
                                    f"<div class='score-bar-wrap'>"
                                    f"<div class='score-bar' style='width:{bar_width}%'></div></div>",
                                    unsafe_allow_html=True,
                                )
                                caption_text = img_row["caption"] or "No caption"
                                st.markdown(f"_{caption_text}_")

                                meta_parts = [f"📅 {img_row['uploaded_at'][:10]}"]
                                if img_row["width"]:
                                    meta_parts.append(f"📐 {img_row['width']}×{img_row['height']}")
                                if img_row["file_size"]:
                                    meta_parts.append(human_filesize(img_row["file_size"]))
                                st.caption(" · ".join(meta_parts))

                                bcol1, bcol2 = st.columns([1, 1])
                                with bcol1:
                                    st.button("✏️ Edit this image", key=f"srch_edit_{img_row['id']}", width="stretch",
                                              on_click=open_editor, args=(img_row["id"],))
                                with bcol2:
                                    versions = get_versions(img_row["id"])
                                    st.caption(f"🕒 {len(versions)} version(s)")
                            st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ Search failed: {e}")
                st.exception(e)

    # Search History
    st.divider()
    with st.expander("📜 Recent Search History", expanded=False):
        history = get_search_history(10)
        if not history:
            st.caption("No searches yet.")
        else:
            for h in history:
                col_h1, col_h2, col_h3 = st.columns([3, 1, 1])
                with col_h1:
                    st.markdown(f"🔍 `{h['query']}`")
                with col_h2:
                    st.caption(f"{h['result_count']} results")
                with col_h3:
                    st.caption(h["searched_at"][11:16] + " UTC")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EDIT IMAGE
# ══════════════════════════════════════════════════════════════════════════════

def open_editor(image_id):
    st.session_state["selected_image_id"] = image_id
    st.session_state["editor_photo"] = image_id
    st.session_state["navigation"] = "✏️ Edit Image"


def page_edit():
    st.title("Photo editor")
    st.write("Make an edit, compare it with the source, and save a new version.")
    images = {row["id"]: row for row in get_all_images()}
    if not images:
        st.info("Upload a photo in Image Library to get started.")
        return

    selected = st.session_state.get("selected_image_id")
    ids = list(images)
    image_id = st.selectbox("Photo", ids, index=ids.index(selected) if selected in images else 0,
                            format_func=lambda key: images[key]["filename"], key="editor_photo")
    row = images[image_id]
    versions = {f"v{v['version_num']:03d}": v for v in get_versions(image_id)}
    sources = {"Original": row, **versions}
    original = media_path(row["filepath"])
    if not original or not Path(original).is_file():
        st.error("The source photo is missing. Choose another photo or upload it again.")
        return

    controls, canvas = st.columns([1, 2.35], gap="large")
    with controls:
        with st.container(border=True):
            st.subheader("Adjustments")
            source_name = st.selectbox("Start from", list(sources), key=f"source_{image_id}")
            mode = st.radio("Editing mode", ["Quick edit", "Gemini"], horizontal=True)
            if mode == "Quick edit":
                preset = st.selectbox("Look", ["Original", "Vivid", "Soft matte", "Black and white", "Sepia", "Oil paint"])
                light = st.slider("Brightness", 50, 150, 100, format="%d%%")
                contrast = st.slider("Contrast", 50, 150, 100, format="%d%%")
                rotation = st.selectbox("Rotate clockwise", [0, 90, 180, 270], format_func=lambda value: f"{value}°")
                prompt = f"{source_name} · {preset} · Brightness {light}% · Contrast {contrast}% · Rotate {rotation}°"
            else:
                prompt_presets = ["Write my own", "Add a calm blue ocean", "Add a dramatic sunset sky",
                                  "Add tropical greenery", "Render as an oil painting",
                                  "Create a snowy winter landscape", "Add city lights at night",
                                  "Convert to high-contrast black and white", "Add studio portrait lighting"]
                prompt_preset = st.selectbox("Prompt preset", prompt_presets)
                prompt = st.text_area("Edit instruction", value="" if prompt_preset == prompt_presets[0]
                                      else prompt_preset, key=f"prompt_{prompt_preset}",
                                      placeholder="Try a warm sunset palette")
                st.caption("Gemini receives this photo and instruction. Image editing requires a billing-enabled Gemini project.")
                generate = st.button("Generate preview", disabled=not (gemini_key() and prompt.strip()),
                                     type="primary")
                if not gemini_key():
                    st.info("Add a Gemini key in the sidebar or switch to Quick edit.")

    source = media_path(sources[source_name]["filepath"])
    if not source or not Path(source).is_file():
        st.error("This version’s file is missing. Select Original to continue.")
        return
    with Image.open(source) as photo:
        before = ImageOps.exif_transpose(photo).convert("RGB")

    output = None
    if mode == "Quick edit":
        output = before
        if preset == "Vivid":
            output = ImageEnhance.Color(output).enhance(1.5)
        elif preset == "Soft matte":
            output = ImageEnhance.Contrast(output).enhance(0.72)
        elif preset == "Black and white":
            output = ImageOps.grayscale(output).convert("RGB")
        elif preset == "Sepia":
            output = ImageOps.colorize(ImageOps.grayscale(output), "#2e2117", "#f5dfb8")
        elif preset == "Oil paint":
            brush = output.copy()
            brush.thumbnail((720, 720), Image.Resampling.LANCZOS)
            brush = brush.filter(ImageFilter.MedianFilter(size=5)).filter(ImageFilter.SMOOTH_MORE)
            brush = ImageOps.posterize(brush, 5).resize(output.size, Image.Resampling.BICUBIC)
            output = Image.blend(brush, output, 0.16)
        output = ImageEnhance.Brightness(output).enhance(light / 100)
        output = ImageEnhance.Contrast(output).enhance(contrast / 100)
        if rotation:
            output = output.rotate(-rotation, expand=True)
    else:
        prompt = prompt.strip()
        preview_key = (image_id, source_name, prompt)
        if generate:
            st.session_state.pop("generated_preview", None)
            try:
                with st.spinner("Generating preview…"):
                    st.session_state["generated_preview"] = (preview_key, edit_image(source, prompt, "gemini"))
            except GeminiEditError as error:
                st.error(str(error))
            except (OSError, ValueError):
                st.error("The image could not be processed. Try a different source photo.")
        saved_preview = st.session_state.get("generated_preview")
        if saved_preview and saved_preview[0] == preview_key:
            output = saved_preview[1]

    with canvas:
        first, second = st.columns(2)
        with first:
            st.subheader("Before")
            st.image(before, caption=source_name, width="stretch")
        with second:
            st.subheader("Preview")
            if output is None:
                st.info("Generate a preview to compare it with the source.")
            else:
                st.image(output, caption=f"{output.width} × {output.height} px", width="stretch")
        if output is not None:
            save, download = st.columns(2)
            changed = mode == "Gemini" or (preset, light, contrast, rotation) != ("Original", 100, 100, 0)
            if save.button("Save as new version", type="primary", disabled=not changed, width="stretch"):
                number = next_version_num(image_id)
                path, thumb = save_pil_image(output, image_id, number)
                insert_version({
                    "id": str(uuid.uuid4()), "image_id": image_id, "version_num": number,
                    "filepath": path, "thumbnail": thumb, "prompt": prompt,
                    "provider": "local" if mode == "Quick edit" else "gemini",
                    "model": "Pillow" if mode == "Quick edit" else GEMINI_IMAGE_MODEL,
                    "created_at": timestamp_now(), "notes": None,
                })
                st.session_state["saved_version"] = f"Saved version v{number:03d}."
                st.rerun()
            buffer = io.BytesIO()
            output.save(buffer, format="PNG")
            download.download_button("Download preview", buffer.getvalue(), "pixelversion-preview.png",
                                     "image/png", width="stretch")
        if message := st.session_state.pop("saved_version", None):
            st.success(message)

    st.subheader("Version history")
    if not versions:
        st.caption("Your saved edits will appear here.")
    for label, version in reversed(list(versions.items())):
        with st.expander(f"{label} · {version['created_at'][:16]} UTC"):
            st.write(version["prompt"] or "Saved edit")
            path = media_path(version["filepath"])
            if path and Path(path).is_file():
                st.image(path, width=240)
                st.download_button(f"Download {label}", Path(path).read_bytes(),
                                   f"{Path(row['filename']).stem}_{label}.png", "image/png",
                                   key=f"dl_{version['id']}")
    with st.expander("Photo caption"):
        st.write(row["caption"] or "This photo has no caption yet.")
        if st.button("Generate caption with Gemini", disabled=not gemini_key()):
            try:
                caption = caption_image(original, "gemini")
                embedding = embed_text(caption, "gemini")
                update_image_caption(image_id, caption, json.dumps(embedding), "gemini")
                st.rerun()
            except Exception:
                st.error("Captioning failed. Check your key and provider availability.")


if page != "🔍 Search":
    upload_photo()

if page == "📚 Image Library":
    page_library()
elif page == "🔍 Search":
    page_search()
else:
    page_edit()
