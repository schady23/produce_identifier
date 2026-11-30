# Produce model review and upgrade — November 6, 2026

The scanner now uses a produce-trained YOLOv8 nano plus the existing YOLO11 nano. The default covers 35 canonical produce categories, compared with the previous five. Both checkpoints together occupy 11,875,374 bytes (11.9 MB) and contain 5,641,753 parameters before inference fusion. Inference stays local on the CPU, with four PyTorch threads at most and the existing 416-pixel live setting.

## Review findings and resulting changes

- The original COCO model only covered apple, banana, orange, carrot, and broccoli. Larger COCO models retain that vocabulary. A produce-trained detector expands recognition while keeping a nano backbone.
- The catalog only had nine products, and raw training names such as `Capsicum`, `Maize`, and `Beetroot` did not match checkout labels. A shared taxonomy now maps these to bell pepper, corn, and beet after validating the original model label hash. The catalog has 69 fictional demo products; 35 have matching default-model labels and the rest are manual choices.
- Replacing the original detector outright lost its useful apple and broccoli coverage. The default bundle retains it alongside the new produce detector. Run with `--model models/yolov8n-fruit-veg.pt` to use just the new 6.3 MB detector, accepting reduced coverage and the loss of the companion's corrections.
- Two detectors can report the same item twice. Boxes with IoU at least 0.55 are merged when labels agree or the stronger detector score exceeds the weaker by at least 0.15. Close disagreements remain as separate detections, causing manual review. These are explicit prototype heuristics on uncalibrated scores, not a calibrated ensemble probability.
- Produce class filtering now happens before class-agnostic NMS, so an unrelated COCO prediction cannot suppress an overlapping produce box. Each child result still passes score, box, class-ID, and label-map validation before merging.
- Startup previously allowed the model library to fetch missing weights implicitly. Setup now downloads pinned revisions with SHA-256 verification; startup rejects missing or changed bundled files with an actionable message. Scanning requires no network connection.

The existing frame buffer, camera/inference workers, geometry conversion, decimal pricing, frozen-frame confirmation, current-weight recheck, and failure controls remain in use.

## Exact default coverage

Apple, banana, beet, bell pepper, bitter melon, bottle gourd, broccoli, cabbage, carrot, cauliflower, cherry, chili pepper, coconut, corn, cucumber, eggplant, ginger, grape, kiwi fruit, mango, melon, okra, onion, orange, pea, peach, pear, pineapple, pomegranate, potato, radish, strawberry, tomato, turnip, and watermelon.

The upstream produce detector has 35 raw classes. Green_Orange and Orange both map to orange, yielding 34 canonical labels; the companion adds broccoli for 35 total. The generic melon class does not establish a particular melon variety. Product variety and organic status still require operator knowledge. Lemon, lime, avocado, and garlic are examples of catalog entries outside default model coverage.

## Model provenance

- Produce detector: [Aniket2003333333/fruit-veg-yolov8n-detector](https://huggingface.co/Aniket2003333333/fruit-veg-yolov8n-detector), revision `d1619d86c694ad5ea5af92ccbb27fa51fae75ae5`, SHA-256 `bc65c27a3a814433c8f1ca0ed1c0a1a9531c3137d3ab07ab1934455c18c3b55a`. The author's model card describes fine-tuning on the fruits-and-vegi dataset. This project did not train the checkpoint or independently reproduce the author's training metrics.
- Companion: [official Ultralytics YOLO11 nano](https://github.com/ultralytics/assets/releases/tag/v8.3.0), SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
- Runtime remains pinned to the project's existing CPU PyTorch and Ultralytics versions. No new inference dependency, text encoder, or GPU is required. Upstream model and runtime licensing information remains available in the linked repositories and [Ultralytics licensing page](https://www.ultralytics.com/license).

Open-vocabulary YOLOE nano/small and broader Open Images candidates were also tried. Their larger vocabulary did not translate into sufficient recognition on these examples to justify making them the default. The shipped configuration uses the compact produce-trained model and the retained baseline.

## Measured comparison

The [sample manifest](../eval/model_upgrade/samples.json) fixes 35 iconic single-product photos, the first two sorted test images for each of those 35 produce categories, and two milk-carton negatives from the [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset), revision `fc80ba90f803d79d0383df52c5a4ac5de99ff6fc`. Attribution and the MIT license are preserved in [samples](../samples/SOURCES.md) and [samples/LICENSE](../samples/LICENSE). These images were used for model selection and smoke checks, not training or confidence-threshold tuning; they are not an untouched final test set.

Results at the app's default 416-pixel setting:

| Check | Original model | New default bundle |
| --- | ---: | ---: |
| Close-ups containing an expected-category detection | 3 / 35 | 18 / 35 |
| Close-ups with the expected category as top label | 3 / 35 | 17 / 35 |
| Wrong eligible checkout suggestions on close-ups | 7 | 6 |
| Store-display images containing an expected-category detection | 8 / 70 | 22 / 70 |
| Wrong eligible checkout suggestions on store images | 7 | 1 |
| Milk negatives with no produce detection | 2 / 2 | 2 / 2 |
| Close-up pipeline p50 / p95 | 19.4 / 21.7 ms | 33.8 / 38.2 ms |
| Store-image pipeline p50 / p95 | 23.2 / 25.5 ms | 39.5 / 51.4 ms |

These are image-level category-presence checks at detector confidence 0.25, with the existing checkout-suggestion threshold 0.60. They are not detection mAP, per-object recall, or checkout accuracy. Store pictures contain multiple items and sometimes other categories in the background. Wrong suggestions are eligible candidates that still require human confirmation; the app never charges automatically. No claim of reliable recognition for all 35 categories follows from a vocabulary count.

The complete [machine-readable results](evidence/model_upgrade.json) retain each input URL/hash, expected label, top prediction, policy result, runtime versions, model hashes, and timings, including the 640-pixel comparison. The original baseline uses its original class-aware NMS settings. The 416-pixel default remains a good speed/coverage tradeoff on these samples; higher resolution did not consistently improve results.

Reproduce from the project folder:

```powershell
.\.venv\Scripts\python.exe compare_models.py --download
.\.venv\Scripts\python.exe verify_requirements.py --ui
```

The comparison downloads only public inputs, caches them under `.runtime/model-samples`, and verifies every checksum. Subsequent runs can omit `--download`. No webcam frames are saved or uploaded.

## Verification and edge limits

All 38 contract, worker, model-adapter, and Qt tests passed. New tests check training-label aliases, raw label-map integrity, duplicate-box merging, separate-object preservation, close label disagreements, new-product pricing/confirmation, and invalid bundle rejection. Actual inference retained the apple prediction at 0.8365 confidence and the $1.50 estimate for 500 g. Both injected pipeline faults were rejected and normal inference recovered. The offscreen Qt flow recognized, froze, priced, and confirmed the sample, then rejected invalid weight.

Twelve warmed runs of that sample measured pipeline p50/p95/p99 of 36.7/41.5/42.3 ms in [verification evidence](evidence/verification.json). These measurements are from this development PC, excluding model startup, camera wait, UI rendering, human input, and frame sampling. Physical camera verification was not rerun for this upgrade. A low-power checkout terminal will need its own latency, memory, and camera tests. The existing bounded frame queue prevents inference load from accumulating frames.

The expanded model remains a prototype. Missed and wrong labels in the comparison show that production checkout needs held-out captures from the actual tray/camera, per-category evaluation, confidence calibration, and likely further produce-specific training. Manual selection and explicit confirmation remain necessary. A physical scale and SKU/variety identification are separate unfinished capabilities.
