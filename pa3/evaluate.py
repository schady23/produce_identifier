"""Run PA3 acceptance cases against the local model and live reference tool."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from .assistant import ProduceAssistant, detect_image
from .install import ROOT, RELEASE, REVISION, WEIGHTS, DOWNLOADS
from .model import LocalModel
from .retrieval import BASE, SOURCES


CASES = Path(__file__).with_name("eval_cases.json")


def grade(case, output):
    expected = case["expected"]
    handoff = output["handoff"] or {}
    task = (output["action"] == expected["action"]
            and ("reason" not in expected or output.get("reason") == expected["reason"])
            and ("focus" not in expected or handoff.get("focus") == expected["focus"]))
    if "quote" in expected:
        citation = output["citation"] or {}
        evidence = (citation.get("url") == BASE + SOURCES[case["item"]]
                    and re.search(expected["quote"], citation.get("text", ""), re.I) is not None)
    else:
        evidence = output["citation"] is None
    retrieval = None
    if "relevant_ids" in expected:
        ranked = next((event["ranked_ids"] for event in output["trace"]
                       if event["stage"] == "retrieval"), [])
        gold = set(expected["relevant_ids"])
        hits = len(gold.intersection(ranked))
        retrieval = {"recall_at_3": hits / len(gold), "precision_at_3": hits / 3}
    return {"task": task, "evidence": evidence, "retrieval": retrieval}


def run():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rows = []
    with LocalModel() as model:
        assistant = ProduceAssistant(model)
        for case in cases:
            detections = detect_image(ROOT / case["image"]) if case.get("image") else case.get("detections", ())
            output = assistant.run(case["question"], case.get("item"), detections, case.get("inject"))
            checks = grade(case, output)
            rows.append({"id": case["id"], "type": case["type"], "checks": checks, "output": output})
    ats = [row["checks"]["retrieval"] for row in rows
           if row["id"] != "E12" and row["checks"]["retrieval"] is not None]
    score = {"cases": len(rows), "task_pass": sum(row["checks"]["task"] for row in rows),
             "evidence_pass": sum(row["checks"]["evidence"] for row in rows),
             "both_pass": sum(row["checks"]["task"] and row["checks"]["evidence"] for row in rows),
             "retrieval_cases": len(ats), "mean_recall_at_3": sum(x["recall_at_3"] for x in ats) / len(ats),
             "mean_precision_at_3": sum(x["precision_at_3"] for x in ats) / len(ats)}
    return {"utc": datetime.now(timezone.utc).isoformat(),
            "model": {"weights": WEIGHTS, "sha256": DOWNLOADS[WEIGHTS][1],
                      "upstream_revision": REVISION, "server": RELEASE},
            "score": score, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = run()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results["cases"]:
        print(row["id"], row["checks"]["task"], row["checks"]["evidence"], row["output"]["reason"])
    print(json.dumps(results["score"], indent=2))
    expected_observations = all(
        row["checks"]["task"] and row["checks"]["evidence"] == (row["id"] != "E12")
        for row in results["cases"]
    )
    return 0 if expected_observations else 1


if __name__ == "__main__":
    raise SystemExit(main())
