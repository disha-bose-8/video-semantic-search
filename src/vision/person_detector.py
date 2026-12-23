"""Person detection on sampled video frames using Ultralytics YOLO.

The model is loaded lazily. The default yolov8n.pt weights are downloaded by
Ultralytics on first use if they are not already cached locally.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2


@dataclass
class PersonDetection:
    video_path: str
    timestamp_sec: float
    frame_index: int
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    def to_dict(self) -> dict:
        return asdict(self)


class PersonDetector:
    """Detect COCO 'person' objects in sampled frames."""

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.35):
        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in the range (0, 1]")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Person detection requires Ultralytics. Install it with "
                "'pip install ultralytics'."
            ) from exc
        self.model = YOLO(model_name)
        self.confidence = confidence

    def detect(self, sampled_frame: Any) -> list[PersonDetection]:
        """Return person bounding boxes for one FrameSampler SampledFrame."""
        result = self.model.predict(
            source=sampled_frame.image,
            conf=self.confidence,
            classes=[0],  # COCO class 0 is person
            verbose=False,
        )[0]

        detections = []
        if result.boxes is None:
            return detections

        for box in result.boxes:
            coords = box.xyxy[0].cpu().tolist()
            detections.append(PersonDetection(
                video_path=sampled_frame.video_path,
                timestamp_sec=float(sampled_frame.timestamp_sec),
                frame_index=int(sampled_frame.frame_index),
                confidence=float(box.conf[0].cpu().item()),
                x1=max(0, int(coords[0])),
                y1=max(0, int(coords[1])),
                x2=min(sampled_frame.image.shape[1], int(coords[2])),
                y2=min(sampled_frame.image.shape[0], int(coords[3])),
            ))
        return detections

    @staticmethod
    def crop_person(frame_image, detection: PersonDetection):
        """Crop a detected person; useful as input to a later jersey OCR stage."""
        crop = frame_image[detection.y1:detection.y2, detection.x1:detection.x2]
        if crop.size == 0:
            raise ValueError("Person bounding box produced an empty crop")
        return crop
