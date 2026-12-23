"""Evidence-backed triple storage and cross-video entity lookup.

This module deliberately does not generate facts from pixels. A detector/VLM/OCR
component must produce a candidate triple and attach its source evidence before
it is stored here. Entity IDs are the explicit linking key across videos.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class EvidenceTriple:
    subject_id: str
    subject_label: str
    predicate: str
    object_label: str
    video_path: str
    timestamp_sec: float
    frame_index: int
    object_id: Optional[str] = None
    confidence: Optional[float] = None
    evidence_text: Optional[str] = None

    def validate(self) -> None:
        required = (self.subject_id, self.subject_label, self.predicate,
                    self.object_label, self.video_path)
        if any(not str(value).strip() for value in required):
            raise ValueError("Triple labels, IDs, predicate and video_path are required")
        if self.timestamp_sec < 0 or self.frame_index < 0:
            raise ValueError("Evidence timestamp and frame index must be non-negative")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


class TripleStore:
    """Append-only JSONL store for triples with frame-level provenance."""

    def __init__(self, path: str = "data/knowledge/triples.jsonl"):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def add(self, triple: EvidenceTriple) -> dict:
        triple.validate()
        record = asdict(triple)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def all(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        records = []
        with open(self.path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid triple store JSON on line {line_number}") from exc
        return records

    def find_entity(self, entity_id: str) -> list[dict]:
        """Return every triple mentioning this exact canonical entity ID."""
        entity_id = entity_id.strip()
        if not entity_id:
            return []
        return [
            item for item in self.all()
            if item.get("subject_id") == entity_id or item.get("object_id") == entity_id
        ]

    def search(self, query: str) -> list[dict]:
        """Simple lexical search over labels, predicates and evidence descriptions."""
        terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if term]
        if not terms:
            return []
        results = []
        for item in self.all():
            haystack = " ".join(str(item.get(key, "")) for key in (
                "subject_label", "predicate", "object_label", "evidence_text"
            )).lower()
            if all(term in haystack for term in terms):
                results.append(item)
        return results

    def entity_summary(self, entity_id: str) -> dict:
        records = self.find_entity(entity_id)
        videos = sorted({record["video_path"] for record in records})
        return {
            "entity_id": entity_id,
            "triple_count": len(records),
            "video_count": len(videos),
            "videos": videos,
            "triples": records,
        }
