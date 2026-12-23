import unittest
from types import SimpleNamespace

from src.vision.person_detector import PersonDetection, PersonDetector


class PersonDetectorTests(unittest.TestCase):
    def test_detection_serializes_with_source_evidence(self):
        detection = PersonDetection(
            video_path="match.mp4", timestamp_sec=4.5, frame_index=135,
            confidence=0.91, x1=10, y1=20, x2=100, y2=200,
        )
        record = detection.to_dict()
        self.assertEqual(record["video_path"], "match.mp4")
        self.assertEqual(record["timestamp_sec"], 4.5)
        self.assertEqual(record["confidence"], 0.91)

    def test_invalid_confidence_is_rejected_before_model_load(self):
        with self.assertRaises(ValueError):
            PersonDetector(confidence=0)


if __name__ == "__main__":
    unittest.main()
