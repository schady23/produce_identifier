# Produce Scanner

A working Windows desktop prototype with a live webcam view, real-time produce labels and bounding boxes, manually entered weight, an estimated price, and customer confirmation. Recognition runs locally; the camera and inference workers keep the interface responsive.

## Project Assignment 3

The **produce exception assistant** is a separate command-line workflow for a grocery attendant. Two local LLM agents route an exception question and select evidence from a live USDA reference. It covers U.S. Fancy size, color, and condition questions for bell peppers, non-sweet peppers, and cucumbers. Output is a cited prompt for inspection or a manual selection outcome. The existing scanner still handles weight, pricing, and confirmation.

Use Windows x64 with Python 3.10–3.12 and internet access to GitHub, Hugging Face, and USDA. The PA3 installer verifies the pinned llama.cpp CPU release and Qwen3 model, downloads about 650 MB, and keeps both under `.tools/pa3`. The model listens only on a temporary loopback port while the CLI runs. The reference tool uses HTTPS. No API key is required.

```powershell
python -m pa3.install
python -m pa3 --item "bell pepper" --question "What is the minimum diameter for U.S. Fancy bell peppers?"
```

For a saved-image run, install the original scanner dependencies and pinned vision models first. An attendant can enter the observed category when the scanner is uncertain.

```powershell
python install_runtime.py
.\.venv\Scripts\python.exe -m pa3 --image samples/Green-Bell-Pepper.jpg --item "bell pepper" --question "What is the minimum diameter for U.S. Fancy bell peppers?"
.\.venv\Scripts\python.exe -m pa3.evaluate --output ".runtime/pa3-evaluation.json"
```

The 12-case suite checks the attendant action and evidence separately. E12 deliberately changes the retrieved diameter from 3 inches to 2. The expected experimental observation is a valid action with an incorrect citation. The runner returns success when it observes that mismatch and all other expectations hold. The recorded run shows the real HTTPS status, source body hashes, agent choices, retrieval rank, and fault traces.

```powershell
python -m pa3 --item "bell pepper" --question "What is the minimum diameter for U.S. Fancy bell peppers?" --inject timeout
python -m pa3 --item "bell pepper" --question "What is the minimum diameter for U.S. Fancy bell peppers?" --inject wrong-diameter
```

The timeout experiment substitutes a deterministic transport exception. The diameter experiment alters only the in-memory passage after a successful network read. [Assignment report](output/pdf/produce-scanner-pa3.pdf) · [Evaluation cases](pa3/eval_cases.json) · [Recorded run](docs/evidence/pa3-evaluation.json)

## Repository and video demo

- [GitHub: produce_identifier](https://github.com/schady23/produce_identifier)
- [YouTube demo: using the Python app with a banana, apple, and lemon](https://youtu.be/K5_JAtlxDCI)

The demo shows the prototype in use; the default model does not have a separate lemon class.

## AI assistance disclosure

I used Codex and GPT-6.1 to build the Python application and to assist with the prototype code.

## Start now

On a fresh checkout, follow **Setup on a fresh checkout** below to install the runtime and model. Then **double-click [start.cmd](start.cmd)** to open the interface with camera index 0.

Alternatively, run this command from the project folder:

```text
.\.venv\Scripts\python.exe live_app.py --camera 0
```

1. Place one loose produce item in view. Labels, scores, and boxes update continuously on the analyzed frame.
2. Enter its measured weight and select g, kg, or lb. Recognition also works with the weight field empty, but confirmation requires valid weight.
3. Click **Freeze frame**, review the image and estimated price, then **Confirm item**.
4. For low confidence or an ambiguous/missing model match, check **Select product manually** and select an active product. Confirming is a demo action using fictional SKUs and prices.
5. Click **Resume live** for the next item. Change the camera index and click Connect if a different camera opens. Stop releases the camera; closing the app also stops capture.

The default [produce model bundle](models/produce-edge.json) combines a **produce-trained YOLOv8 nano** with the original YOLO11 nano. It covers **35 produce categories instead of 5**, including onion, cucumber, potato, tomato, bell pepper, kiwi, mango, cauliflower, ginger, and watermelon. The two checkpoints total **11.9 MB / 5.64 million parameters** and run on the CPU with no cloud service or text encoder. Nearby duplicate boxes are merged; close disagreements require manual review. See the [review, complete category list, and measured comparison](docs/model_upgrade.md).

The catalog contains **69 fictional demo products**, including manual choices outside model coverage. Lemon, lime, avocado, and other unsupported categories still need manual selection; adding a catalog entry does not train the detector. To use only the produce-trained model for the lowest CPU cost:

```text
.\.venv\Scripts\python.exe live_app.py --model models/yolov8n-fruit-veg.pt
```

To compare the older Open Images model, install with `--include-broad-model`, then run:

```text
.\.venv\Scripts\python.exe live_app.py --model models/yolov8n-oiv7.pt
```

Use a plain tray, steady lighting, and keep hands out of view where possible. Scores are uncalibrated; the 0.60 automatic-suggestion threshold is a prototype policy. A category does not establish variety or organic status. Detection can miss objects, so the one-item restriction also depends on the operator.

## Reproduce verification

```text
.\.venv\Scripts\python.exe verify_requirements.py --camera 0 --ui
```

Close the live interface before running camera verification so only one process owns the camera. This command runs contract/policy tests, actual-model inference on a public produce sample, both fault injections, warmed latency measurements, camera capture/inference, and Qt integration checks. UI integration uses an offscreen display and a public sample; it tests the interface behavior without saving your webcam images.

Latest verification (November 6, 2026): **38 tests passed**, actual apple prediction at **84% detector confidence**, correct **$1.50** estimate for 500 g at $3/kg, both injected faults caught, and normal inference recovered. The actual-model Qt workflow also passed. For 12 warmed public-image runs at size 416, the new bundle's pipeline p50/p95/p99 were **36.7/41.5/42.3 ms** on this development PC. These exclude camera/human waiting, UI rendering, startup, and frame-sampling intervals; they are not deployment-device timings. Earlier [camera verification](docs/evidence/camera_verification.json) used the original model; the new bundle has not been rechecked on physical checkout hardware.

The fixed comparison found the expected category in **18/35 close-up reference images**, versus **3/35** with the original model. Store-display images improved from **8/70 to 22/70**. These illustrative category-presence checks also recorded wrong suggestions and missed categories; they do not establish checkout accuracy. Reproduce the full 107-image comparison with:

```text
.\.venv\Scripts\python.exe compare_models.py --download
```

The first run downloads attributed, checksum-verified public samples into `.runtime/model-samples`. Later runs can omit `--download`. Results, including failures and per-image predictions, are saved to [model comparison evidence](docs/evidence/model_upgrade.json).

[Requirement report](docs/part2_report.md) | [Machine-readable evidence](docs/evidence/verification.json) | [Interface preview](docs/evidence/interface.png) | [Test output](docs/evidence/tests.txt)

## Interface update

The interface uses a minimal paper/ink palette, a muted green accent, and code-drawn dither details. Dropdowns, settings, and the Qt file picker have explicit readable colors. Camera reconnects wait in a background worker, live frames cannot resize the control layout, and weight editing updates price without restarting recognition. Restart the app to load source changes.

## Pipeline failure controls

With the camera or sample preview running, click **Settings / pipeline checks** and choose **Inject normalization fault** or **Inject label-map fault**. The next frame is rejected with a named boundary and a JSONL log record; the app recovers on the next normal pass. Resume the preview before injecting a fault if the image is frozen.

The original single-scan CLI is still available:

```text
.\.venv\Scripts\python.exe prototype.py --image samples/Granny-Smith-crop.jpg --weight 500 --unit g
.\.venv\Scripts\python.exe prototype.py --image samples/Granny-Smith-crop.jpg --weight 500 --unit g --inject bad-normalization
.\.venv\Scripts\python.exe prototype.py --image samples/Granny-Smith-crop.jpg --weight 500 --unit g --inject wrong-label-map
```

## Setup on a fresh checkout

Use Windows and Python 3.10-3.12, then run `python install_runtime.py`. It creates `.venv`, installs the pinned CPU inference and Qt dependencies, and downloads/checks both compact checkpoints. The produce-trained checkpoint is pinned to an exact upstream revision; all weights are checked against SHA-256 before loading. Model downloads happen during setup, and scanning works offline. Add `--include-broad-model` to download Open Images weights too. `--offline` requires cached model files and wheels in `.tools/wheels` (or already installed dependencies). Restart the app after upgrading.

## Files and logs

- `live_app.py`: Qt interface, matched-frame overlays, live/frozen review, manual selection, and confirmation controls.
- `ui_theme.py`: application palette, popup styling, dither accents, and a video viewport with stable layout geometry.
- `live_engine.py`: single-slot frame buffer, camera/inference workers, versioned settings, error recovery, and confirmation checks.
- `prototype.py` / `pipeline_core.py`: shared pipeline, model adapter, contracts, unit conversion, catalog rules, and decimal pricing.
- `verify_requirements.py`: repeatable actual-model and hardware verification.
- `model_assets.py` / `models/produce-edge.json`: pinned checkpoint sources and default model configuration.
- `produce_taxonomy.py`: canonical grocery names and model-label aliases.
- `compare_models.py` / `eval/model_upgrade/samples.json`: repeatable comparison against the original model.
- `catalog.json`: 69 demo items; all SKUs/prices are fictional. Multiple active SKUs for one label require manual selection.
- `docs/part2_report.md`: all seven assignment components, with measured evidence and remaining limitations.

Live statistics/errors and confirmations are appended to `logs/live.jsonl`. Runtime caches stay inside the project. The latest frame replaces earlier unprocessed frames; queues do not grow with camera FPS. Confirmations refer to a frozen analyzed frame, and current weight and active catalog are rechecked before saving. No webcam images are saved during normal use or verification. The exported interface preview uses the attributed public sample listed in [samples/SOURCES.md](samples/SOURCES.md).

The proposal/research documents and Part 2 report preserve the earlier implementation and measurements. [Model upgrade review](docs/model_upgrade.md) describes the current recognition model. Training on checkout captures, a physical scale, full produce coverage, and deployment validation remain future work.
