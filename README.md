# PixelVersion Studio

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

1. Open **Image Library** to view the bundled photo or upload a PNG, JPEG, or WebP.
2. With a working Gemini key, caption and index an image, then search for it using a short description. Search compares the query embedding with saved caption embeddings using cosine similarity.
3. In **Edit Image**, pick the sample image and open its existing version or apply a prompt. Each new edit saves a separate file with a sequential version number and a download action.

| Component | Role |
|---|---|
| `app/main.py` | Library, search, and editing pages |
| `app/ai_clients.py` | Gemini captioning and embeddings, plus edit prompt preparation and generation |
| `app/database.py` | SQLite storage for images, versions, and search history |
| `app/image_utils.py` | Image storage, thumbnail generation, and path resolution for moved libraries |

The edit flow prepares a prompt with Gemini and sends the prompt to the image-generation service. If image generation fails after planning, the app can fall back to a local color adjustment. A fallback may not match the requested edit. Live AI features need an internet connection and a valid Gemini key.

## Verification

The bundled media and version files use paths resolved within the current checkout. The local checks exercised the Streamlit pages and SQLite storage. Search and new-edit checks use simulated provider responses. Live Gemini and image-generation calls require a credentialed run.

## Viva explanation

“The app keeps the original photo and stores edited versions separately. For search, it turns the photo caption and the user’s query into vectors. It compares those vectors to rank matching photos. SQLite records each edit’s prompt, timestamp, and version number so users can review earlier edits.”
