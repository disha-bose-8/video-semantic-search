# Video Semantic Search

Natural-language search over uploaded videos, with timestamped frame matches and clip extraction. The current retrieval pipeline uses OpenCLIP embeddings and FAISS. An additional evidence-backed triple-store foundation is included for structured relationships and explicit cross-video entity lookup.

## Current pipeline

1. **Upload** – Videos are saved under `data/raw_videos/`.
2. **Frame sampling** – OpenCV samples frames at a configurable interval (1 second by default).
3. **Image embedding** – OpenCLIP (`ViT-B-32-quickgelu`, pretrained with `openai` weights) converts each sampled frame into an L2-normalized embedding.
4. **Indexing** – Frame embeddings are stored in a FAISS `IndexFlatIP` index. Since vectors are normalized, inner-product ranking is equivalent to cosine-similarity ranking. Video paths, frame indices, and timestamps are stored separately as metadata.
5. **Text search** – A natural-language query is encoded by the same CLIP model. FAISS retrieves the most similar indexed frames.
6. **Clip grouping** – Nearby matching frames from the same video are grouped into timestamped ranges.
7. **Clip extraction** – The API can extract an MP4 using a source video and a returned time range.

## Example workflow

```bash
# Upload a video
curl -X POST "http://localhost:8000/upload_video" \
  -F "file=@/path/to/video.mp4"

# Index the uploaded video
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"video.mp4","interval_sec":1.0}'

# Search indexed videos
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query":"a player wearing jersey number 17","top_k":20}'
```

A jersey-number query is currently a visual-text similarity search. CLIP may retrieve relevant-looking frames, but this alone does not read the number, verify a player's identity, or establish that the same person appears across videos.

## Structured evidence foundation

The `src/knowledge/triple_store.py` module introduces an append-only JSONL store for evidence-backed subject–predicate–object triples. Each record includes:

- A canonical `subject_id` and human-readable subject label
- A predicate and object label (plus optional `object_id`)
- Source video path, timestamp and frame index
- Optional confidence and evidence description

The same canonical entity ID can be used in records from different videos. `TripleStore.find_entity()` retrieves all records mentioning that exact ID, and `entity_summary()` reports the videos in which it appears. This provides a foundation for cross-video entity lookup while preserving frame-level provenance.

**Important scope boundary:** this module stores and retrieves triples supplied to it; it does not yet detect people, read jersey numbers, assign canonical identities, or automatically generate triples from video. Those extraction and entity-resolution components are the next development stage. The triple store is currently a Python module, not yet exposed through FastAPI endpoints.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check API status and whether an index is loaded |
| POST | `/upload_video` | Save an uploaded video |
| POST | `/index` | Sample and add video frames to the FAISS index |
| POST | `/search` | Retrieve and group frames matching a text query |
| POST | `/extract_clip` | Extract an MP4 from a video path and time range |
| GET | `/clips/{filename}` | Serve an extracted MP4 |

Interactive API documentation is available at `http://localhost:8000/docs`.

## Tests

Run the triple-store unit tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

The tests cover exact entity-ID lookup across multiple video sources and confidence validation. They do not evaluate visual detection or automatic triple extraction.

## Tech stack

Python · OpenCV · OpenCLIP · FAISS · FastAPI · PyTorch · MoviePy

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000
```

The CLIP model and pretrained weights are loaded when indexing or searching for the first time, so that request may take longer.

## Generated data and privacy

Runtime data is kept under `data/`:

- `raw_videos/` – uploaded source videos
- `index/` – FAISS index, configuration and frame metadata
- `flagged_frames/` – frames saved by the standalone utility
- `clips_extracted/` – extracted MP4 clips
- `knowledge/` – structured triple records

Generated media, indexes and knowledge records are ignored by Git. Do not commit private videos or derived data containing sensitive information.

## Roadmap

1. Add a person/object and text-reading pipeline to produce candidate observations from sampled frames.
2. Convert observations into timestamped triples with evidence references.
3. Add entity resolution so the same entity can be linked across videos, with conservative matching and review for uncertain matches.
4. Expose structured triple ingestion and entity lookup through FastAPI.
5. Add hybrid retrieval that combines CLIP similarity with structured entity/relationship search.
6. Evaluate frame retrieval, text reading, triple quality and cross-video identity linking on a manually annotated test set.
