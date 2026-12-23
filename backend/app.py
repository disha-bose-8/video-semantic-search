"""
backend/app.py

FastAPI backend for video semantic retrieval and person detection.
"""
from __future__ import annotations

import os
import shutil
import sys
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.indexing.build_index import ClipIndex  # noqa: E402
from src.query.search import VideoSearcher, ClipRange  # noqa: E402
from src.utils.video_io import extract_clip, make_clip_output_path  # noqa: E402
from src.indexing.frame_sampler import FrameSampler  # noqa: E402

RAW_VIDEOS_DIR = os.path.join(REPO_ROOT, "data", "raw_videos")
CLIPS_DIR = os.path.join(REPO_ROOT, "data", "clips_extracted")
INDEX_DIR = os.path.join(REPO_ROOT, "data", "index")

for directory in (RAW_VIDEOS_DIR, CLIPS_DIR, INDEX_DIR):
    os.makedirs(directory, exist_ok=True)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 20
    merge_gap_sec: float = 2.0
    pad_sec: float = 0.5
    min_score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    results: List[dict]


class IndexRequest(BaseModel):
    video_path: str
    interval_sec: float = Field(default=1.0, gt=0)


class IndexResponse(BaseModel):
    video_path: str
    num_frames_indexed: int
    total_index_size: int


class PersonDetectionRequest(BaseModel):
    video_path: str
    interval_sec: float = Field(default=1.0, gt=0)
    confidence: float = Field(default=0.35, gt=0, le=1)
    max_frames: int = Field(default=500, gt=0, le=5000)


class ExtractClipRequest(BaseModel):
    video_path: str
    start_sec: float
    end_sec: float


class ExtractClipResponse(BaseModel):
    clip_filename: str
    clip_url: str


app = FastAPI(title="Video Semantic Search API", version="1.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    def __init__(self):
        self.embedder = None
        self.searcher: Optional[VideoSearcher] = None
        self.person_model = None

    def get_embedder(self):
        if self.embedder is None:
            from src.indexing.embed_frames import ClipEmbedder
            print("Loading CLIP model (first request)...")
            self.embedder = ClipEmbedder()
            print(f"CLIP model loaded on {self.embedder.device}")
        return self.embedder

    def get_person_model(self):
        if self.person_model is None:
            from ultralytics import YOLO
            print("Loading YOLO person detector (first detection request)...")
            self.person_model = YOLO("yolov8n.pt")
        return self.person_model

    def reload_searcher(self):
        if not os.path.exists(os.path.join(INDEX_DIR, "index.faiss")):
            self.searcher = None
            return
        self.searcher = VideoSearcher(index_dir=INDEX_DIR, embedder=self.get_embedder())


state = AppState()


@app.on_event("startup")
def startup_event():
    try:
        state.reload_searcher()
        if state.searcher is not None:
            print(f"Loaded existing index with {len(state.searcher.index)} vectors.")
    except Exception as exc:
        print(f"No existing index loaded at startup: {exc}")


def resolve_video_path(value: str) -> str:
    path = value if os.path.isabs(value) else os.path.join(RAW_VIDEOS_DIR, value)
    path = os.path.abspath(path)
    # Relative paths must remain inside the raw videos directory.
    if not os.path.isabs(value) and os.path.commonpath([RAW_VIDEOS_DIR, path]) != RAW_VIDEOS_DIR:
        raise HTTPException(status_code=400, detail="Invalid video path")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Video not found: {path}")
    return path


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": state.searcher is not None,
        "index_size": len(state.searcher.index) if state.searcher else 0,
        "person_detector_loaded": state.person_model is not None,
    }


@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")
    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required")
    dest_path = os.path.join(RAW_VIDEOS_DIR, filename)
    with open(dest_path, "wb") as out_file:
        shutil.copyfileobj(file.file, out_file)
    return {"video_path": filename, "saved_to": dest_path}


@app.post("/index", response_model=IndexResponse)
def index_video(req: IndexRequest):
    video_path = resolve_video_path(req.video_path)
    embedder = state.get_embedder()
    sampled_frames = list(FrameSampler(interval_sec=req.interval_sec).sample(video_path))
    if not sampled_frames:
        raise HTTPException(status_code=400, detail="No frames could be sampled from this video")
    frame_embeddings = embedder.embed_sampled_frames(sampled_frames)
    if os.path.exists(os.path.join(INDEX_DIR, "index.faiss")):
        clip_index = ClipIndex.load(INDEX_DIR)
    else:
        clip_index = ClipIndex(embed_dim=embedder.embed_dim)
    clip_index.add_frame_embeddings(frame_embeddings)
    clip_index.save(INDEX_DIR)
    state.reload_searcher()
    return IndexResponse(
        video_path=video_path,
        num_frames_indexed=len(frame_embeddings),
        total_index_size=len(clip_index),
    )


@app.post("/detect_people")
def detect_people(req: PersonDetectionRequest):
    """Detect people in sampled frames and return timestamped bounding boxes."""
    video_path = resolve_video_path(req.video_path)
    detector = state.get_person_model()
    detections = []
    sampled_count = 0
    sampler = FrameSampler(interval_sec=req.interval_sec)
    for sampled_frame in sampler.sample(video_path):
        sampled_count += 1
        if sampled_count > req.max_frames:
            break
        result = detector.predict(
            source=sampled_frame.image,
            conf=req.confidence,
            classes=[0],
            verbose=False,
        )[0]
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            detections.append({
                "video_path": video_path,
                "timestamp_sec": sampled_frame.timestamp_sec,
                "frame_index": sampled_frame.frame_index,
                "confidence": float(box.conf[0].cpu().item()),
                "bbox_xyxy": [
                    max(0, int(x1)), max(0, int(y1)),
                    min(sampled_frame.image.shape[1], int(x2)),
                    min(sampled_frame.image.shape[0], int(y2)),
                ],
            })
    return {
        "video_path": video_path,
        "sampled_frames_processed": min(sampled_count, req.max_frames),
        "person_detections": len(detections),
        "detections": detections,
        "note": "YOLO detects people only; this endpoint does not identify individuals or read jersey numbers.",
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if state.searcher is None:
        raise HTTPException(status_code=400, detail="No index available. Index a video first.")
    ranges: List[ClipRange] = state.searcher.search(
        query_text=req.query,
        top_k=req.top_k,
        merge_gap_sec=req.merge_gap_sec,
        pad_sec=req.pad_sec,
        min_score=req.min_score,
    )
    return SearchResponse(query=req.query, results=[item.to_dict() for item in ranges])


@app.post("/extract_clip", response_model=ExtractClipResponse)
def extract_clip_endpoint(req: ExtractClipRequest):
    video_path = resolve_video_path(req.video_path)
    if req.end_sec <= req.start_sec:
        raise HTTPException(status_code=400, detail="end_sec must be greater than start_sec")
    output_path = make_clip_output_path(video_path, req.start_sec, req.end_sec, output_dir=CLIPS_DIR)
    try:
        extract_clip(video_path, req.start_sec, req.end_sec, output_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Clip extraction failed: {exc}")
    filename = os.path.basename(output_path)
    return ExtractClipResponse(clip_filename=filename, clip_url=f"/clips/{filename}")


@app.get("/clips/{filename}")
def get_clip(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(CLIPS_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
