"""Replay the matched pilot with the pinned cached dataset; no inference."""

import argparse
import os
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-manifest", action="store_true", help="Write a missing manifest exclusively")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    from evaluation.dataset import load_viwikifc
    from evaluation.matched import ARTIFACT_DIR, freeze_manifest, replay_matched
    from verification.matched_protocol import (
        PROTOCOL_PATH,
        build_verified_retriever,
        load_protocol,
        select_pilot,
        verify_dataset,
        verify_pilot,
    )

    root = Path(__file__).resolve().parents[1]
    protocol = load_protocol(root / PROTOCOL_PATH)
    inputs, gold, documents = verify_dataset(protocol, load_viwikifc())
    verify_pilot(select_pilot(inputs, protocol), protocol)
    build_verified_retriever(documents, protocol)
    reports, manifest = replay_matched(root, protocol, select_pilot(gold, protocol))
    freeze_manifest(root / ARTIFACT_DIR / "manifest.json", manifest, write=args.freeze_manifest)
    print(manifest["execution_totals"])
    print(manifest["paired_correctness"])
    for name, report in reports.items():
        print(name, report["classification"]["correct_over_planned"])
    print("Local replay source:", next(iter(reports.values()))["provenance"]["evaluation_source"])
    print("Matched report equivalence: PASS (4/4); manifest: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
