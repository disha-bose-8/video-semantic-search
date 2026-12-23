# Video Semantic Search

Search video content using natural-language text queries. The backend samples frames from uploaded videos, embeds the frames and text queries with OpenCLIP, and retrieves visually similar moments using FAISS.

## How it works

1. **Upload** – Videos are saved under `data/raw_videos/`.
2. **Frame sampling** – OpenCV samples frames at a configurable interval (1 second by default).
3. **Image embedding** – OpenCLIP (`ViT-B-32-quickgelu`, pretrained with `openai` weights) converts each sampled frame into an L2-normalized embedding.
4. **Indexing** – The frame embeddings are stored in a FAISS `IndexFlatIP` index. Since the vectors are normalized, inner-product ranking is equivalent to cosine-similarity ranking. Video paths, frame indices, and timestamps are stored in a separate metadata file.
5. **Text search** – A natural-language query is encoded by the same CLIP model. FAISS retrieves the most similar indexed frames.
6. **Clip grouping** – Matching frames from the same video are grouped when their timestamps are within a configurable time gap. The API returns start/end timestamps and similarity scores.
7. **Clip extraction** – The `/extract_clip` endpoint can extract an MP4 using a returned video path and time range.

## Example

A query such as `"a player wearing jersey number 17"` is treated as a text description. CLIP ranks frames according to visual-text similarity and returns the strongest matches. It does **not** perform OCR, guarantee jersey-number recognition, identify a person across videos, or generate subject-predicate-object triples. Similarity scores are retrieval scores, not confidence that an identity or event has been verified.

## API workflow

Start the API, upload a video, index it, and search it.

```bash
# 1. Upload a video
curl -X POST "http://localhost:8000/upload_video" \
  -F "file=@/path/to/video.mp4"

# 2. Index the uploaded video (sample one frame per second)
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"video.mp4","interval_sec":1.0}'

# 3. Search all indexed videos
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query":"a player wearing jersey number 17","top_k":20}'

# 4. Extract a clip using a result's video_path, start_sec, and end_sec
curl -X POST "http://localhost:8000/extract_clip" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"video.mp4","start_sec":10.0,"end_sec":15.0}'
```

The search response contains the matching video path, start and end timestamps, similarity score, number of grouped frame hits, and the timestamps of those hits. Clip extraction is a separate request.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check API status and whether an index is loaded |
| POST | `/upload_video` | Save an uploaded video under `data/raw_videos/` |
| POST | `/index` | Sample and add a video's frames to the FAISS index |
| POST | `/search` | Retrieve and group frames matching a text query |
| POST | `/extract_clip` | Extract an MP4 from a video path and time range |
| GET | `/clips/{filename}` | Serve an extracted MP4 |

Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs) while the server is running.

## Tech stack

Python · OpenCV · OpenCLIP · CLIP · FAISS · FastAPI · PyTorch · MoviePy

## Setup

Run these commands from the repository root.

```powershell
# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Start the API
uvicorn backend.app:app --reload --port 8000
```

The CLIP model and pretrained weights are loaded when the first indexing or search operation needs them, so that first request can take longer.

## Generated data

Runtime data is kept under `data/`:

- `raw_videos/` – uploaded source videos
- `index/` – FAISS index, configuration, and frame metadata
- `flagged_frames/` – images saved by the standalone `scripts/save_flagged_frames.py` utility
- `clips_extracted/` – extracted MP4 clips

These generated files are ignored by Git; only `.gitkeep` files are tracked. Do not commit private or large source videos, generated indexes, or extracted media.

## Current scope and limitations

The repository currently contains a CLIP-based frame retrieval pipeline and a FastAPI backend. It does not currently contain a frontend, object/person detector, OCR or jersey-number reader, identity tracking across videos, knowledge graph, triple-generation module, or LLM-based reasoning. A text query mentioning a jersey number is matched by visual-text similarity; it is not a verified identity lookup.

