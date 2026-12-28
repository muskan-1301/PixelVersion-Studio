# PixelVersion Studio

**Live demo** · [Open PixelVersion Studio](https://pixelversion-muskan.streamlit.app/)

**Saras course** · Automate with Gen AI & Agents
**Student** · Muskan Dawar

PixelVersion Studio is a Streamlit photo library with AI-assisted captioning, text search, and editable version history. It stores originals separately from edited copies and uses SQLite to link each version to the image and prompt that produced it.

## Run locally

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/main.py
```

Open `http://localhost:8501`. You can browse the bundled image and its saved version without an API key. For AI features, copy `.env.example` to `.env` and set `GEMINI_API_KEY`, or enter the key in the sidebar. Keep the key out of commits.

## Demo

1. Under **Add a photo**, choose or drop a PNG, JPEG, WebP, or HEIC file up to 20 MB. Click **Add and open in editor**. You can upload and edit without an API key.
2. With a working Gemini key, caption and index an image, then search for it using a short description. Search compares the query embedding with saved caption embeddings using cosine similarity.
3. In **Edit Image**, choose **Quick edit** to try a look, adjust brightness and contrast, or rotate the photo without an API key. Compare the source and preview, then **Save as new version** or download the PNG. Select a saved version under **Start from** to edit it again.
4. Choose **Gemini** for prompt-based generation, which requires a visitor-provided API key. Hosted uploads and edits are stored for the current browser session. Download any image you want to keep.

| Component | Role |
|---|---|
| `app/main.py` | Library, search, and editing pages |
| `app/ai_clients.py` | Gemini captioning and embeddings, plus edit prompt preparation and generation |
| `app/database.py` | SQLite storage for images, versions, and search history |
| `app/image_utils.py` | Image storage, thumbnail generation, and path resolution for moved libraries |

The edit flow prepares a prompt with Gemini and sends the prompt to the image-generation service. If image generation fails after planning, the app can fall back to a local color adjustment. A fallback may not match the requested edit. Live AI features need an internet connection and a valid Gemini key.

## Verification

The bundled media and version files use paths resolved within the current checkout. The local checks exercised the Streamlit pages and SQLite storage. Search and new-edit checks use simulated provider responses. Live Gemini and image-generation calls require a credentialed run.
