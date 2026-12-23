# Video Semantic Search

Natural-language search over uploaded videos, timestamped frame matches and clip extraction, with an initial person-detection endpoint and an evidence-backed triple-store foundation.

## Current capabilities

### 1. Semantic video retrieval

1. Upload videos into `data/raw_videos/`.
2. OpenCV samples frames at a configurable interval (1 second by default).
3. OpenCLIP (`ViT-B-32-quickgelu`, pretrained with `openai` weights) embeds frames and text queries.
4. FAISS `IndexFlatIP` retrieves visually similar frames. With L2-normalized vectors, inner-product ranking is equivalent to cosine-similarity ranking.
5. Nearby matches from the same video are grouped into timestamped ranges, and clips can be extracted.

### 2. Person detection (new)

The `POST /detect_people` endpoint runs Ultralytics YOLOv8 Nano on sampled frames and returns person bounding boxes with confidence scores, frame indices and timestamps. The pretrained `yolov8n.pt` weights are downloaded automatically by Ultralytics the first time the endpoint is used, if not already cached.

Example request:

```json
{
  "video_path": "match.mp4",
  "interval_sec": 1.0,
  "confidence": 0.35,
  "max_frames": 500
}
```

This detects the COCO `person` class. It does **not** identify a specific person, read jersey numbers, track identities across videos, or generate triples. Bounding boxes are candidate person regions that can feed a later jersey/OCR and entity-linking stage. Processing is capped at 500 sampled frames by default to avoid unexpectedly long requests.

### 3. Evidence-backed triple storage foundation

`src/knowledge/triple_store.py` stores subject–predicate–object records in JSONL with canonical entity IDs and frame-level provenance (video path, timestamp and frame index). Exact canonical IDs can be used to retrieve records associated with an entity across videos.

This store does not generate triples from video or decide whether two detections depict the same person. Those capabilities remain future work.

## API workflow

Upload and index a video:

```bash
curl -X POST "http://localhost:8000/upload_video" -F "file=@/path/to/video.mp4"
curl -X POST "http://localhost:8000/index" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"match.mp4","interval_sec":1.0}'
```

Detect people in sampled frames:

```bash
curl -X POST "http://localhost:8000/detect_people" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"match.mp4","interval_sec":1.0,"confidence":0.35,"max_frames":500}'
```

Search semantically and extract a clip:

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query":"a player taking a penalty","top_k":20}'

curl -X POST "http://localhost:8000/extract_clip" \
  -H "Content-Type: application/json" \
  -d '{"video_path":"match.mp4","start_sec":10.0,"end_sec":15.0}'
```

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | API and model/index status |
| POST | `/upload_video` | Save an uploaded video |
| POST | `/index` | Sample and index video frames |
| POST | `/detect_people` | Return timestamped YOLO person detections |
| POST | `/search` | Retrieve semantically similar frame ranges |
| POST | `/extract_clip` | Extract a video segment |
| GET | `/clips/{filename}` | Serve an extracted MP4 |

Interactive API documentation: `http://localhost:8000/docs`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000
```

The first semantic-search request loads OpenCLIP. The first person-detection request loads YOLO and may download `yolov8n.pt`; both can take longer than subsequent requests.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The unit tests cover triple-store lookup/validation and the serialization of person-detection evidence. They do not measure detector accuracy or test jersey OCR/identity matching.

## Project structure

- `backend/app.py` – FastAPI endpoints
- `src/indexing/` – frame sampling and CLIP indexing
- `src/query/` – semantic retrieval and clip grouping
- `src/vision/person_detector.py` – reusable YOLO person-detection component
- `src/knowledge/triple_store.py` – evidence-backed triple storage and entity lookup
- `src/utils/video_io.py` – clip extraction
- `tests/` – unit tests

## Roadmap

1. Add jersey-number OCR on detected person/upper-body crops, with confidence and image evidence.
2. Add person tracking within each video so detections across nearby frames can be grouped into tracklets.
3. Build conservative cross-video entity linking; do not assume matching jersey numbers alone prove identity.
4. Generate timestamped triples from verified observations.
5. Combine CLIP retrieval with structured entity/relationship queries.
6. Evaluate detection, OCR, retrieval and entity-linking performance on manually annotated videos.

## Generated data and privacy

Runtime data is stored under `data/` (raw videos, FAISS index, flagged frames, extracted clips and knowledge records). Generated content is ignored by Git. Do not commit private videos or derived data containing sensitive information.
