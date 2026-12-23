import os
import tempfile
import unittest

from src.knowledge.triple_store import EvidenceTriple, TripleStore


class TripleStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = TripleStore(os.path.join(self.tmp.name, "triples.jsonl"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_entity_lookup_cross_references_videos(self):
        self.store.add(EvidenceTriple(
            subject_id="player-17", subject_label="Player 17",
            predicate="wearing", object_label="jersey 17",
            video_path="match-a.mp4", timestamp_sec=12.0, frame_index=360,
        ))
        self.store.add(EvidenceTriple(
            subject_id="player-17", subject_label="Player 17",
            predicate="taking", object_label="penalty",
            video_path="match-b.mp4", timestamp_sec=44.0, frame_index=1320,
        ))
        summary = self.store.entity_summary("player-17")
        self.assertEqual(summary["video_count"], 2)
        self.assertEqual(summary["triple_count"], 2)

    def test_rejects_invalid_confidence(self):
        triple = EvidenceTriple(
            subject_id="p1", subject_label="Player",
            predicate="wearing", object_label="jersey",
            video_path="match.mp4", timestamp_sec=1.0, frame_index=30,
            confidence=1.5,
        )
        with self.assertRaises(ValueError):
            self.store.add(triple)


if __name__ == "__main__":
    unittest.main()
