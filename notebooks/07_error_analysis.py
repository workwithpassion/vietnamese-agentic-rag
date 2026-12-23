"""Phase 1.6.7 learning draft: inspect frozen pilot without inference."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import json
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    # E1: point to the existing repository (local or Molab).
    # Start a fresh kernel so datasets/HF see offline flags before import.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    _candidates = (
        Path.cwd(),
        Path.cwd().parent,
        Path("/marimo/rag-matched-e5d02a7"),
    )
    _override = os.environ.get("RAG_ANALYSIS_ROOT")
    if _override:
        root = Path(_override).resolve()
    else:
        root = next(
            (_p.resolve() for _p in _candidates if (_p / "src/evaluation/dataset.py").is_file()),
            None,
        )
    if root is None or not (root / "src/evaluation/dataset.py").is_file():
        raise FileNotFoundError("Set RAG_ANALYSIS_ROOT to the verified repository.")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "src"))

    from evaluation import classification_metrics
    from evaluation.dataset import load_viwikifc
    from verification.matched_protocol import (
        PROTOCOL_PATH,
        canonical_bytes,
        execution_schedule,
        load_protocol,
        select_pilot,
        verify_dataset,
        verify_pilot,
    )

    print("E1 repository:", root)
    print("E1 analysis only: offline dataset; no model/API/retrieval calls")
    return (
        PROTOCOL_PATH,
        canonical_bytes,
        classification_metrics,
        execution_schedule,
        hashlib,
        json,
        load_protocol,
        load_viwikifc,
        mo,
        pd,
        root,
        select_pilot,
        verify_dataset,
        verify_pilot,
    )


@app.cell
def _(
    PROTOCOL_PATH,
    canonical_bytes,
    execution_schedule,
    hashlib,
    json,
    load_protocol,
    load_viwikifc,
    root,
    select_pilot,
    verify_dataset,
    verify_pilot,
):
    # E2: verify the original run before joining any gold labels.
    _artifact_dir = root / PROTOCOL_PATH.parent
    _expected = {
        "execution.jsonl": (296993, "4f25d0c49680e6f516fc129d48c36501abcf17680b41f1455c2d2c2f579c991c"),
        "reports/b1_qwen.json": (12794, "a3cd62c5a0b0b336bcab4821294ffdc2bc5eb2c112a55dd0388be71ccd433d14"),
        "reports/b2_qwen.json": (15134, "248b93ee9dd4cea04b494194234d92276c42da32dfdb2f5b6e33868506c36065"),
        "reports/b1_gemini.json": (12235, "e0100816a792d9b4b638dbf5f1e487cb364556883acf1b82cf14f7719ed5e58d"),
        "reports/b2_gemini.json": (14809, "280166eeb75ae331c7955386a6063a9ad73d8fe05e1108cfddb9363166a83be3"),
    }
    protocol = load_protocol(root / PROTOCOL_PATH)
    for _name, (_size, _digest) in _expected.items():
        _raw = (_artifact_dir / _name).read_bytes()
        assert len(_raw) == _size and hashlib.sha256(_raw).hexdigest() == _digest, _name
    _raw_journal = (_artifact_dir / "execution.jsonl").read_bytes()
    _envelopes = [json.loads(_line) for _line in _raw_journal.splitlines()]
    for _envelope in _envelopes:
        assert hashlib.sha256(canonical_bytes(_envelope["event"])).hexdigest() == _envelope["sha256"]
    _events = [_entry["event"] for _entry in _envelopes]
    terminals = [_event for _event in _events if _event["kind"] == "terminal"]
    _schedule = execution_schedule(protocol)
    assert len(_events) == 242 and len(terminals) == len(_schedule) == 120
    for _event, _task in zip(terminals, _schedule, strict=True):
        assert all(_event[_key] == _value for _key, _value in _task.items())
    _inputs, _gold, documents = verify_dataset(protocol, load_viwikifc())
    pilot_inputs = select_pilot(_inputs, protocol)
    verify_pilot(pilot_inputs, protocol)
    pilot_gold = select_pilot(_gold, protocol)
    assert len(pilot_gold) == 30
    print("E2 frozen protocol, journal, reports, dataset fingerprints and pilot: PASS")
    return documents, pilot_gold, pilot_inputs, protocol, terminals


@app.cell
def _(classification_metrics, documents, pd, pilot_gold, pilot_inputs, terminals):
    # E3: create a record-level diagnostic table. Gold is evaluation-only.
    _claim_map = pilot_inputs.set_index("record_id")["claim"].to_dict()
    _sources = documents.set_index("document_id")["text"].to_dict()
    _gold = pilot_gold.set_index("record_id")
    _observations = []
    for _event in terminals:
        _record_id = _event["record_id"]
        _result = _event["result"]
        _truth = _gold.loc[_record_id, "verdict"]
        _source_id = _gold.loc[_record_id, "source_document_id"]
        _source_id = _source_id if pd.notna(_source_id) else None
        _is_b2 = _event["method"] == "B2"
        _retrieved_ids = _result["retrieved_ids"]
        _observed = _is_b2 and _result["retrieval_successful_calls"] == 1
        _available = _source_id is not None
        _rank = None
        if _observed and _available:
            _rank = next((_i for _i, _id in enumerate(_retrieved_ids, 1) if _id == _source_id), None)
        _hit = (_rank is not None) if _observed and _available else None
        _valid = _result["status"] == "ok"
        _predicted = _result["predicted_verdict"]
        assert (_predicted in classification_metrics.LABEL_ORDER) if _valid else _predicted is None
        _correct = _valid and _predicted == _truth
        _parsed = _result["parsed"] or {}
        _outcome = "correct" if _correct else "valid_wrong" if _valid else "failure"
        _observations.append({
            "execution_index": _event["execution_index"],
            "record_id": _record_id,
            "provider": _event["provider"],
            "method": _event["method"],
            "claim": _claim_map[_record_id],
            "gold_verdict": _truth,
            "predicted_verdict": _predicted,
            "status": _result["status"],
            "error_code": _result["error_code"],
            "valid": _valid,
            "correct": _correct,
            "outcome": _outcome,
            "source_document_id": _source_id,
            "source_text": _sources.get(_source_id),
            "retrieval_observed": _observed if _is_b2 else None,
            "source_rank": _rank,
            "source_hit": _hit,
            "retrieved_documents": _result["retrieved_documents"],
            "cited_ids": _parsed.get("evidence_ids"),
            "explanation": _parsed.get("explanation"),
        })
    analysis_rows = pd.DataFrame(_observations)
    analysis_rows["source_rank"] = analysis_rows["source_rank"].astype("Int64")
    analysis_rows["source_hit"] = analysis_rows["source_hit"].astype("boolean")
    assert len(analysis_rows) == 120
    assert not analysis_rows.duplicated(["provider", "method", "record_id"]).any()
    assert int(analysis_rows["valid"].sum()) == 86
    assert int(analysis_rows["correct"].sum()) == 52
    assert int(analysis_rows["outcome"].eq("failure").sum()) == 34
    print("E3 record-level alignment: PASS (120 planned / 86 valid / 52 correct / 34 failures)")
    return (analysis_rows,)


@app.cell
def _(analysis_rows, pd):
    # E4: separate operational failures, label errors, and source observations.
    _outcomes = pd.crosstab(
        [analysis_rows["provider"], analysis_rows["method"]],
        analysis_rows["outcome"],
    ).reindex(columns=["correct", "valid_wrong", "failure"], fill_value=0)
    print("E4 outcome counts:")
    print(_outcomes.to_string())
    print("\nFailures by provider, method, status and code:")
    print(analysis_rows.loc[~analysis_rows["valid"]].groupby(
        ["provider", "method", "status", "error_code"], dropna=False
    ).size().to_string())
    _valid = analysis_rows.loc[analysis_rows["valid"]]
    print("\nValid label transitions (not including failures):")
    print(_valid.groupby(
        ["provider", "method", "gold_verdict", "predicted_verdict"]
    ).size().to_string())
    _b2 = analysis_rows.loc[analysis_rows["method"].eq("B2")].copy()
    _b2["source_observation"] = _b2["source_hit"].map({True: "hit", False: "miss"}).fillna("unknown")
    print("\nB2 source observation vs outcome (not a causal error taxonomy):")
    print(_b2.groupby(
        ["provider", "source_observation", "outcome"]
    ).size().to_string())
    return


@app.cell
def _(analysis_rows, mo):
    # E5: review ALL Qwen B2 valid wrong cases plus any observed source miss.
    # These are selected diagnostic cases, not a representative benchmark sample.
    _qwen = analysis_rows.loc[
        analysis_rows["provider"].eq("Qwen") & analysis_rows["method"].eq("B2")
    ]
    review_cases = _qwen.loc[
        (_qwen["valid"] & ~_qwen["correct"]) | _qwen["source_hit"].eq(False).fillna(False)
    ].sort_values("execution_index")
    print("E5 selected Qwen B2 cases:", len(review_cases))
    print(review_cases[[
        "record_id", "gold_verdict", "predicted_verdict", "source_rank", "cited_ids",
    ]].to_string(index=False))
    case_picker = mo.ui.dropdown(
        options=review_cases["record_id"].tolist(),
        value=review_cases["record_id"].iloc[0],
        label="Case to inspect",
    )
    case_picker
    return case_picker, review_cases


@app.cell
def _(case_picker, mo, review_cases):
    # E6: human evidence assessment. No automatically assigned semantic cause.
    _case = review_cases.loc[review_cases["record_id"].eq(case_picker.value)].iloc[0]
    _lines = [
        f"### {_case['record_id']}",
        f"**Claim:** {_case['claim']}",
        f"**Gold:** {_case['gold_verdict']} | **Prediction:** {_case['predicted_verdict']}",
        f"**Dataset source ({_case['source_document_id']}):** {_case['source_text']}",
        f"**Model explanation:** {_case['explanation']}",
        f"**Citations:** {_case['cited_ids']}",
        "#### Actual retrieved context",
    ]
    for _doc in _case["retrieved_documents"] or []:
        _lines.append(f"- Rank {_doc['rank']} ({_doc['document_id']}): {_doc['text']}")
    _lines.extend([
        "#### Human review (pending)",
        "1. Does the dataset source alone support/refute the full claim, or leave it unresolved?",
        "2. Does the actual retrieved context support/refute the full claim, or leave it unresolved?",
        "3. Do the cited IDs and explanation semantically justify the prediction?",
        "4. Is the label or evidence scope ambiguous? What observation supports your assessment?",
    ])
    mo.md("\n\n".join(_lines))
    return


@app.cell
def _(review_cases):
    # E7: export all diagnostic cases for human review.
    for _case in review_cases.to_dict("records"):
        print("=" * 80)
        print("Record ID:", _case["record_id"])
        print("Claim:", _case["claim"])
        print("Gold:", _case["gold_verdict"])
        print("Prediction:", _case["predicted_verdict"])
        print("Source rank:", _case["source_rank"])
        print("Gold source:", _case["source_text"])
        print("Explanation:", _case["explanation"])
        print("Cited IDs:", _case["cited_ids"])

        print("\nRetrieved evidence:")

        for _doc in _case["retrieved_documents"] or []:
            print(
                f"Rank {_doc['rank']} "
                f"({_doc['document_id']}): {_doc['text']}"
            )

        print()
    return


@app.cell
def _(analysis_rows, documents, pd, pilot_gold, protocol):
    # E8: source-only diagnostic eligibility, offline evaluation only.
    _b2 = analysis_rows.loc[
        analysis_rows["provider"].eq("Qwen")
        & analysis_rows["method"].eq("B2")
    ].set_index("record_id")
    assert _b2.index.is_unique
    _document_index = documents.set_index("document_id")
    assert _document_index.index.is_unique
    _corpus = _document_index["text"].to_dict()
    assert list(pilot_gold["record_id"]) == protocol["pilot_record_ids"]
    assert set(_b2.index) == set(protocol["pilot_record_ids"])

    _source_rows = []
    for _gold_row in pilot_gold.itertuples(index=False):
        _record_id = _gold_row.record_id
        _source_id = _gold_row.source_document_id
        _record = _b2.loc[_record_id]
        _docs = _record["retrieved_documents"]
        assert isinstance(_docs, list)
        assert all(_corpus[_doc["document_id"]] == _doc["text"] for _doc in _docs)
        _available = bool(pd.notna(_source_id) and _source_id in _corpus)
        _rank = next(
            (_i for _i, _doc in enumerate(_docs, 1)
             if _available and _doc["document_id"] == _source_id),
            None,
        )
        if _available:
            assert bool(_record["source_hit"]) == (_rank is not None)
            if _rank is not None:
                assert int(_record["source_rank"]) == _rank
            else:
                assert pd.isna(_record["source_rank"])
        else:
            assert pd.isna(_record["source_hit"])
        _source_rows.append({
            "record_id": _record_id,
            "source_only_eligible": _available,
            "source_rank": _rank,
            "b2_correct": bool(_record["correct"]),
            "b2_valid": bool(_record["valid"]),
        })

    oracle_preflight = pd.DataFrame(_source_rows)
    oracle_preflight["source_rank"] = oracle_preflight["source_rank"].astype("Int64")
    _eligible = oracle_preflight.loc[oracle_preflight["source_only_eligible"]]
    assert len(oracle_preflight) == 30
    assert _eligible["record_id"].is_unique

    print("E8 source-only diagnostic preflight")
    print("Planned claims:", len(oracle_preflight))
    print("Available source:", len(_eligible))
    print("Unavailable source:", len(oracle_preflight) - len(_eligible))
    print("Source at rank 1:", int(_eligible["source_rank"].eq(1).sum()))
    print("Source at ranks 2-5:", int(_eligible["source_rank"].between(2, 5).sum()))
    print("Source miss:", int(_eligible["source_rank"].isna().sum()))
    print("Recorded B2 valid:", int(oracle_preflight["b2_valid"].sum()))
    print("Recorded B2 correct:", int(oracle_preflight["b2_correct"].sum()))
    print("E8 source-only preflight: PASS (no new inference or retrieval)")
    return (oracle_preflight,)


@app.cell
def _(documents, oracle_preflight, pilot_gold, pilot_inputs, protocol, root):
    # E9: reconstruct and verify the candidate; no file writes or model calls.
    from verification.source_only_protocol import build_candidate as _build_candidate
    from verification.matched_protocol import canonical_bytes as _canonical_bytes, sha256 as _sha256

    assert oracle_preflight["record_id"].tolist() == protocol["pilot_record_ids"]
    assert bool(oracle_preflight["source_only_eligible"].all())
    oracle_protocol, oracle_tasks = _build_candidate(root, protocol, pilot_inputs, pilot_gold, documents)
    oracle_protocol_sha256 = _sha256(_canonical_bytes(oracle_protocol))
    print("E9 experiment:", oracle_protocol["experiment_id"])
    print("Planned tasks:", len(oracle_tasks))
    print("Backbone:", oracle_protocol["backbone"])
    print("Prompt SHA-256:", oracle_protocol["prompt_sha256"])
    print("Source mapping SHA-256:", oracle_protocol["source_mapping_sha256"])
    print("Task payload SHA-256:", oracle_protocol["task_payload_sha256"])
    print("Candidate protocol SHA-256:", oracle_protocol_sha256)
    print("Gold-label/source-ID isolation: PASS (neutral evidence ID E1)")
    print("E9 protocol candidate: PASS (not frozen; no files or inference)")
    return oracle_protocol, oracle_protocol_sha256, oracle_tasks


@app.cell
def _(oracle_protocol, oracle_protocol_sha256, oracle_tasks, root):
    # E10: validate frozen identity and inspect progress. No inference.
    from verification.source_only_protocol import ARTIFACT_DIR, require_frozen
    from verification.source_only_runner import read_journal

    _directory = root / ARTIFACT_DIR
    require_frozen(_directory, oracle_protocol, oracle_protocol_sha256)
    _journal = _directory / "execution.jsonl"
    source_only_terminal_count = 0
    if _journal.exists():
        with _journal.open("rb") as _file:
            _, _terminals = read_journal(_file, oracle_protocol, oracle_tasks)
        source_only_terminal_count = len(_terminals)
    print("E10 frozen protocol: PASS")
    print(f"Source-only journal: {source_only_terminal_count}/30 terminal tasks")
    print("Run the separately authorized CLI on Molab; this notebook never generates predictions.")
    return (source_only_terminal_count,)


@app.cell
def _(oracle_protocol, oracle_tasks, pilot_gold, root, source_only_terminal_count):
    # E11: replay official gold and compare the paired outcomes only when complete.
    from evaluation.source_only_review import completed_review

    source_only_review = None
    if source_only_terminal_count == 30:
        _bundle, source_only_review = completed_review(root, oracle_protocol, oracle_tasks, pilot_gold)
        print("E11 classification:", _bundle["evaluation_report"]["classification"])
        print("Recorded Qwen B2:", _bundle["recorded_qwen_b2_classification"])
        print("Paired outcomes:", _bundle["paired_correctness"])
        print("E11 completed source-only replay: PASS")
    else:
        print("Source-only inference pending. Complete the 30-task journal and re-run E10.")
    return (source_only_review,)


@app.cell
def _(mo, source_only_review):
    # E12: record-level review, including failures and source misses.
    _lines = ["Source-only case review pending."]
    if source_only_review is not None:
        _columns = [
            "record_id", "verdict", "b2_verdict", "source_only_verdict",
            "b2_outcome", "source_only_outcome", "source_rank_in_b2",
        ]
        print("E12 paired record outcomes:")
        print(source_only_review[_columns].to_string(index=False))
        _review = source_only_review.loc[
            ~source_only_review["b2_correct"] | ~source_only_review["source_only_correct"]
            | source_only_review["source_rank_in_b2"].isna()
        ]
        print("Selected cases for semantic human review:", len(_review))
        _lines = []
        for _row in _review.itertuples(index=False):
            _lines.extend([
                f"### {_row.record_id}",
                f"Claim: {_row.claim}",
                f"Official gold: {_row.verdict}; B2: {_row.b2_outcome} ({_row.b2_verdict}); "
                f"source-only: {_row.source_only_outcome} ({_row.source_only_verdict})",
                f"Dataset-associated source: {_row.source_text}",
                f"Source-only explanation: {_row.source_only_explanation}",
                f"B2 explanation: {_row.b2_explanation}",
            ])
            for _doc in _row.b2_context or []:
                _lines.append(f"- B2 rank {_doc['rank']} ({_doc['document_id']}): {_doc['text']}")
        _lines.append("Human review: decide source sufficiency, context sufficiency, label ambiguity "
                      "and verifier reasoning separately. A failure is not NEI.")
    mo.md("\n\n".join(_lines))
    return


if __name__ == "__main__":
    app.run()
