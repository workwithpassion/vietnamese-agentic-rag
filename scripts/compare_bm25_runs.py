"""Compare two Phase 1.6.2 reports and their sibling prediction files."""

import argparse
import json
import math
from pathlib import Path

RTOL = ATOL = 1e-9
METRIC_ATOL = 1e-12


def load_run(path: Path) -> tuple[dict, list[dict]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    name = report["predictions_file"]
    if Path(name).name != name or not name.endswith(".jsonl"):
        raise ValueError("predictions_file must name a sibling .jsonl file")
    rows = [
        json.loads(line) for line in path.with_name(name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != report["num_queries"]:
        raise ValueError(f"{name}: prediction count does not match the report")
    if len({row["record_id"] for row in rows}) != len(rows):
        raise ValueError(f"{name}: duplicate prediction record IDs")
    return report, rows


def compare_runs(reference_path: Path, candidate_path: Path) -> tuple[int, int]:
    reference, left = load_run(reference_path)
    candidate, right = load_run(candidate_path)
    for field in (
        "phase", "method", "dataset_id", "dataset_revision", "split", "configuration",
        "fingerprint_format", "tokenized_fingerprint_format",
        "dataset_fingerprints", "tokenized_fingerprints", "num_queries",
        "source_available", "empty_retrievals", "available_source_misses_at_10",
    ):
        if reference[field] != candidate[field]:
            raise ValueError(f"Reports differ in {field}")

    score_count = 0
    for a, b in zip(left, right, strict=True):
        record = a["record_id"]
        if record != b["record_id"]:
            raise ValueError(f"Record order mismatch: {record} vs {b['record_id']}")
        if a["retrieved_ids"] != b["retrieved_ids"]:
            raise ValueError(f"Ranking mismatch for {record}: {a['retrieved_ids']} vs {b['retrieved_ids']}")
        for row in (a, b):
            if len(row["retrieved_scores"]) != len(row["retrieved_ids"]):
                raise ValueError(f"Missing or extra scores for {record}")
        for rank, (expected, actual) in enumerate(zip(a["retrieved_scores"], b["retrieved_scores"]), 1):
            if not (math.isfinite(expected) and math.isfinite(actual)
                    and abs(actual - expected) <= ATOL + RTOL * abs(expected)):
                raise ValueError(f"Score mismatch for {record} at rank {rank}: {expected} vs {actual}")
            score_count += 1

    reference_metrics = {row["scope"]: row for row in reference["metrics"]}
    candidate_metrics = {row["scope"]: row for row in candidate["metrics"]}
    if reference_metrics.keys() != candidate_metrics.keys():
        raise ValueError("Metric scopes differ")
    for scope, row in reference_metrics.items():
        other = candidate_metrics[scope]
        if row.keys() != other.keys():
            raise ValueError(f"Metric fields differ for {scope}")
        for name, expected in row.items():
            actual = other[name]
            if isinstance(expected, float) and isinstance(actual, (int, float)):
                if math.isclose(expected, actual, abs_tol=METRIC_ATOL, rel_tol=0):
                    continue
            elif actual == expected:
                continue
            raise ValueError(f"Metric mismatch for {scope} {name}: {expected} vs {actual}")
    return len(left), score_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        queries, scores = compare_runs(args.reference, args.candidate)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"MATCH: dataset/token fingerprints, {queries} ordered rankings, {scores} scores, and metrics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
