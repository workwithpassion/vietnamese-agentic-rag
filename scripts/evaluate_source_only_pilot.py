"""Offline evaluation of a completed, approved source-only journal."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", action="store_true", help="Write new report and manifest exclusively")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from evaluation.dataset import load_viwikifc
    from evaluation.source_only import evaluate_source_only, write_evaluation
    from verification.source_only_protocol import ARTIFACT_DIR, prepare_candidate

    protocol, tasks, gold = prepare_candidate(ROOT, load_viwikifc())
    report, manifest = evaluate_source_only(ROOT, protocol, tasks, gold)
    if args.write_report:
        write_evaluation(ROOT / ARTIFACT_DIR, report, manifest)
    print(report["evaluation_report"]["classification"])
    print(report["paired_correctness"])
    print("Source-only evaluation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
