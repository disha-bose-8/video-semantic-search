# Video Semantic Search

Search video content using natural-language queries. The project samples video frames, represents them with CLIP embeddings, and retrieves visually relevant moments without requiring manual tags.

## How it works

1. **Frame sampling** – OpenCV samples frames at a fixed time interval. The default interval is 1 second and can be changed when indexing a video.
2. **Embedding** – CLIP (ViT-B-32-quickgelu with OpenAI pretrained weights) converts each sampled frame into an L2-normalized image embedding. Text queries are encoded into the same embedding space.
3. **Indexing** – Frame embeddings are stored in a FAISS `IndexFlatIP` index. Because the vectors are L2-normalized, inner-product search is equivalent to cosine-similarity search. Frame timestamps and video paths are stored separately as metadata.
4. **Retrieval** – A text query is embedded and compared with the indexed frames. The highest-scoring frame matches are grouped into timestamped clip ranges when they are close together in the same video.
5. **Serving** – A FastAPI backend exposes endpoints for uploading videos, indexing them, searching, and extracting matching clips.

## Why CLIP?

CLIP maps images and text into a shared embedding space. This allows a text description to retrieve visually related video frames without requiring a separate set of manually written tags.

## Example workflow

Start the API, upload a video, index it, and search it with a natural-language query.

```bash
# Upload a video
curl -X POST "http://localhost:8000/upload_video" \
  -F "file=@/path/to/video.mp4"

# Index the uploaded video (sample one frame per second)
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"video.mp4","interval_sec":1.0}'

# Search the indexed video
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query":"a person walking","top_k":20}'
```

The search endpoint returns matching video paths, start and end timestamps, similarity scores, and the number of frame hits grouped into each result. The example query above illustrates the request format; retrieval quality depends on the indexed video.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check API status and whether an index is loaded |
| POST | `/upload_video` | Upload a video |
| POST | `/index` | Sample and index a video |
| POST | `/search` | Search indexed frames with a text query |
| POST | `/extract_clip` | Extract a clip using a video path and start/end timestamps |
| GET | `/clips/{filename}` | Retrieve an extracted clip |

Interactive API documentation is available at `http://localhost:8000/docs` while the server is running.

## Tech stack

Python · OpenCV · CLIP (OpenCLIP) · FAISS · FastAPI · PyTorch · MoviePy

## Setup

Run these commands from the repository root.

```bash
# Create and activate a virtual environment
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Start the API
uvicorn backend.app:app --reload --port 8000
```

The CLIP model is loaded when it is first needed. The first indexing or search operation may therefore take longer while the model and pretrained weights are loaded.

## Project status

The repository contains the video indexing and search pipeline and a FastAPI backend. A frontend is not currently included.
