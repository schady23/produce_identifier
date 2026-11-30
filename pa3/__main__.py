"""Run the PA3 produce exception assistant on an image or observed category."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .assistant import ProduceAssistant, detect_image
from .model import LocalModel, ModelError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="saved frame for the local PA2 detector")
    parser.add_argument("--item", help="category observed by the attendant, for example bell pepper")
    parser.add_argument("--question", required=True, help="U.S. Fancy size, color, or condition question")
    parser.add_argument("--inject", choices=("timeout", "wrong-diameter"))
    args = parser.parse_args()
    if args.image is None and args.item is None:
        parser.error("give --image, --item, or both")
    try:
        with redirect_stdout(sys.stderr):
            detections = detect_image(args.image) if args.image is not None else ()
        with LocalModel() as model:
            result = ProduceAssistant(model).run(args.question, args.item, detections, args.inject)
    except (ModelError, ValueError, OSError) as exc:
        parser.exit(2, f"PA3 startup/input error: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
