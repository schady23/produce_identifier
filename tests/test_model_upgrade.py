import json
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

import numpy as np

from live_engine import Frame, Packet, confirm_snapshot, load_catalog
from pipeline_core import ContractError, PRODUCE, decide, label_hash, validate_detections
from produce_taxonomy import canonical_label
from prototype import YoloDetector, merge_model_rows


class ModelUpgradeTests(unittest.TestCase):
    def test_training_labels_map_to_the_checkout_catalog(self):
        for source, expected in {"Capsicum": "bell pepper", "Beetroot": "beet",
                                 "Bitter_Gourd": "bitter melon", "Bottle_Gourd": "bottle gourd",
                                 "Chilli": "chili pepper", "EggPlant": "eggplant",
                                 "Green_Orange": "orange", "Kiwi": "kiwi fruit",
                                 "Maize": "corn", "Peas": "pea",
                                 "Garden asparagus": "asparagus", "Common fig": "fig"}.items():
            with self.subTest(source=source):
                self.assertEqual(canonical_label(source), expected)
                self.assertIn(expected, PRODUCE)

    def test_alias_translation_preserves_raw_label_map_validation(self):
        names = {0: "Capsicum", 1: "Beetroot"}
        rows = np.array([[1, 2, 20, 30, .9, 0]], dtype=np.float32)
        result = validate_detections(rows, names, label_hash(names), 320)
        self.assertEqual(result[0]["label"], "bell pepper")
        with self.assertRaises(ContractError):
            validate_detections(rows, {0: "Beetroot", 1: "Capsicum"}, label_hash(names), 320)

    def test_duplicate_models_do_not_turn_one_item_into_two(self):
        rows = [[10, 10, 100, 100, .9, 0], [12, 12, 99, 99, .8, 0]]
        merged = merge_model_rows(rows)
        self.assertEqual(merged.shape, (1, 6))
        self.assertAlmostEqual(float(merged[0, 4]), .9, places=6)

    def test_separate_items_still_block_automatic_selection(self):
        rows = [[10, 10, 100, 100, .9, 0], [150, 10, 250, 100, .8, 0]]
        merged = merge_model_rows(rows)
        self.assertEqual(len(merged), 2)
        names = {0: "Apple"}
        detections = validate_detections(merged, names, label_hash(names), 320)
        self.assertEqual(decide(detections, Decimal(".5"), load_catalog())["reason"],
                         "multiple_produce_detections")

    def test_close_label_disagreement_requires_manual_review(self):
        rows = [[10, 10, 100, 100, .85, 0], [12, 12, 99, 99, .8, 1]]
        merged = merge_model_rows(rows)
        self.assertEqual(len(merged), 2)
        names = {0: "Apple", 1: "Mango"}
        detections = validate_detections(merged, names, label_hash(names), 320)
        self.assertEqual(decide(detections, Decimal(".5"), load_catalog())["status"], "manual_selection")

    def test_strong_match_suppresses_weak_duplicate_label(self):
        merged = merge_model_rows([[10, 10, 100, 100, .85, 0], [12, 12, 99, 99, .4, 1]])
        self.assertEqual(len(merged), 1)
        self.assertEqual(int(merged[0, 5]), 0)
        self.assertEqual(merge_model_rows([]).shape, (0, 6))

    def test_new_product_confirmation_uses_current_weight(self):
        detections = [{"label": "onion", "score": .9, "box_model_px": [0, 0, 32, 32]}]
        packet = Packet(Frame(np.zeros((32, 32, 3), dtype=np.uint8), 1, 0, 1),
                        {"scan_id": "onion", "detections": detections}, {"threshold": .6}, 0)
        result = confirm_snapshot(packet, "750", "g", load_catalog(), "DEMO_ONION")
        self.assertEqual(result["selected"]["label"], "onion")
        self.assertEqual(result["selected"]["estimated_total_usd"], "1.35")

    def test_invalid_bundle_cannot_load_arbitrary_or_missing_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bundle.json"
            for spec in [
                {"version": "unknown", "checkpoints": []},
                {"version": "produce-model-bundle-v1", "checkpoints": []},
                {"version": "produce-model-bundle-v1", "checkpoints": [{"file": "../bad.pt"}]},
                {"version": "produce-model-bundle-v1", "checkpoints": [{"file": "yolo11n.pt"}]},
            ]:
                path.write_text(json.dumps(spec), encoding="utf-8")
                with self.subTest(spec=spec), self.assertRaises(ContractError) as caught:
                    YoloDetector(path, "cpu")
                self.assertEqual(caught.exception.boundary, "model->startup")


if __name__ == "__main__":
    unittest.main()
