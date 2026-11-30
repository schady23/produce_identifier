"""Reproduce the fixed public-image model comparison; no camera or training data.

Run with --download once to fetch attributed inputs into .runtime/model-samples.
Image-level expected categories measure recognition presence, not detection mAP.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import urllib.request

import cv2
import numpy as np

from live_engine import load_catalog
from model_assets import sha256
from pipeline_core import PRODUCE, label_hash, require
from prototype import ROOT, DEFAULT_MODEL, YoloDetector, scan

SAMPLES = ROOT / "eval/model_upgrade/samples.json"
CACHE = ROOT / ".runtime/model-samples"


class LegacyDetector(YoloDetector):
    """Preserve the original COCO adapter settings for a fair baseline."""
    def infer(self, tensor, size):
        import torch
        results = self.model.predict(source=torch.from_numpy(tensor), imgsz=size,
                                     device=self.device, conf=.25, iou=.45, max_det=300,
                                     classes=None, agnostic_nms=False, verbose=False)
        require(len(results) == 1 and results[0].boxes is not None,
                "inference->postprocessing", "missing baseline result")
        require(label_hash(dict(results[0].names)) == self.map_hash,
                "inference->postprocessing", "baseline label map mismatch")
        return results[0].boxes.data.cpu().numpy()


def get_sample(case, download):
    path = CACHE / case["file"]
    if not path.exists() and download:
        temporary = path.with_suffix(".download")
        with urllib.request.urlopen(case["url"], timeout=60) as stream:
            temporary.write_bytes(stream.read())
        require(sha256(temporary) == case["sha256"], "evaluation->input", "sample checksum mismatch")
        temporary.replace(path)
    require(path.is_file(), "evaluation->input", "Missing samples; rerun compare_models.py --download")
    require(sha256(path) == case["sha256"], "evaluation->input", "cached sample checksum mismatch")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    require(image is not None, "evaluation->input", "sample cannot be decoded")
    return image


def summarize(cases):
    positives = [c for c in cases if c["expected_label"] is not None]
    negatives = [c for c in cases if c["expected_label"] is None]
    times = [c["service_latency_ms"] for c in cases]
    return {
        "positive_images": len(positives),
        "images_with_expected_label": sum(c["expected_detected"] for c in positives),
        "distinct_expected_categories_detected": len({c["expected_label"] for c in positives if c["expected_detected"]}),
        "correct_top_label": sum(c["top_label"] == c["expected_label"] for c in positives),
        "negative_images": len(negatives),
        "negatives_without_produce": sum(c["top_label"] is None for c in negatives),
        "wrong_checkout_suggestions": sum(c["status"] == "confirmation_required"
                                          and c["candidate_label"] != c["expected_label"] for c in cases),
        "latency_ms": {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, choices=[320, 416, 640], default=[416, 640])
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evidence/model_upgrade.json")
    args = parser.parse_args()
    manifest = json.loads(SAMPLES.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(lambda case: get_sample(case, args.download), cases))
    catalog = load_catalog()
    import torch
    report = {
        "timestamp_unix_s": time.time(), "processor": platform.processor(),
        "runtime": {"torch": torch.__version__, "ultralytics": version("ultralytics")},
        "sample_manifest_sha256": sha256(SAMPLES), "sample_count": len(cases),
        "scope": "Fixed illustrative image-level category-presence checks, not box-annotated detection accuracy or deployment validation. Store images can contain other produce in the background.",
        "runs": [],
    }
    for name, factory, weights in [("original", LegacyDetector, ROOT / "models/yolo11n.pt"),
                                   ("produce_edge", YoloDetector, DEFAULT_MODEL)]:
        detector = factory(weights, "cpu")
        for size in args.sizes:
            # Warm this resolution before measured, varied image runs.
            scan(frames[0], "500", "g", catalog, detector, size, .6, None, {"scan_id": "warmup"})
            results = []
            for case, image in zip(cases, frames):
                event = {"scan_id": case["file"]}
                output = scan(image, "500", "g", catalog, detector, size, .6, None, event)
                produce = [d for d in output["detections"] if d["label"] in PRODUCE]
                best = max(produce, key=lambda d: d["score"], default={})
                results.append(dict(case, top_label=best.get("label"), top_score=best.get("score"),
                    expected_detected=any(d["label"] == case["expected_label"] for d in produce),
                    status=output["status"], reason=output["reason"],
                    candidate_label=output["candidates"][0]["label"] if output["candidates"] else None,
                    service_latency_ms=event["service_latency_ms"]))
            groups = {group: summarize([r for r in results if r["group"] == group])
                      for group in sorted({r["group"] for r in results})}
            run = {"name": name, "size": size, "model": detector.manifest,
                   "summary": summarize(results), "groups": groups, "cases": results}
            report["runs"].append(run)
            print(json.dumps({"name": name, "size": size, "groups": groups}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
