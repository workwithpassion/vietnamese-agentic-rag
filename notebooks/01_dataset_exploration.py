# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "datasets==5.1.0",
#     "huggingface-hub==2.7.0",
#     "marimo==0.26.1",
#     "matplotlib",
#     "pandas==3.0.6",
#     "scikit-learn==1.9.1",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Phase 1.5 — ViWikiFC Dataset Exploration

    ## Objectives

    - Verify dataset provenance.
    - Inspect dataset structure and splits.
    - Analyze label distribution.
    - Identify missing and duplicate records.
    - Examine evidence mapping and data leakage.
    - Assess suitability for dependent multi-hop retrieval.

    ## Research Project

    Vietnamese Agentic RAG — D-CCAR

    ## Dataset

    High-Will/ViWikiFC
    """)


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    import json
    import sys

    from datasets import load_dataset
    from huggingface_hub import HfApi
    from importlib.metadata import version
    from datetime import datetime, timezone

    return (
        HfApi,
        datetime,
        json,
        load_dataset,
        mo,
        pd,
        plt,
        sys,
        timezone,
        version,
    )


@app.cell
def _(sys):
    DATASET_ID = "High-Will/ViWikiFC"
    SEED = 42

    PAPER_URL = "https://aclanthology.org/2026.lrec-1.869/"
    DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"

    PAPER_REPORTED_TOTAL = 20916

    print("Dataset:", DATASET_ID)
    print("Random seed:", SEED)
    print("Python:", sys.version.split()[0])
    return DATASET_ID, PAPER_REPORTED_TOTAL, SEED


@app.cell
def _(DATASET_ID, HfApi):
    DATASET_REVISION = "0089cbaac1a58458893b11c5cc067c4a37843f8c"
    dataset_info = HfApi().dataset_info(DATASET_ID, revision=DATASET_REVISION)
    if dataset_info.sha != DATASET_REVISION:
        raise ValueError("Dataset metadata did not resolve to the pinned revision")

    print("Dataset ID:", DATASET_ID)
    print("Revision:", DATASET_REVISION)
    print("Last modified:", dataset_info.last_modified)
    return (DATASET_REVISION,)


@app.cell
def _(DATASET_ID, DATASET_REVISION, load_dataset):
    dataset = load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
    )

    dataset
    return (dataset,)


@app.cell
def _(dataset, pd):
    split_summary = pd.DataFrame([
        {
            "split": split_name,
            "num_rows": len(split_data),
            "num_columns": len(split_data.column_names),
        }
        for split_name, split_data in dataset.items()
    ])

    split_summary
    return (split_summary,)


@app.cell
def _(PAPER_REPORTED_TOTAL, dataset):
    actual_total = sum(
        len(split_data)
        for split_data in dataset.values()
    )

    print("Paper reported:", PAPER_REPORTED_TOTAL)
    print("Actual total:", actual_total)
    print("Difference:", actual_total - PAPER_REPORTED_TOTAL)
    return (actual_total,)


@app.cell
def _(dataset):
    for split_name, split_data in dataset.items():
        print(f"\nSplit: {split_name}")
        print("Columns:", split_data.column_names)
        print("Features:", split_data.features)


@app.cell
def _(dataset, json):
    raw_sample = dataset["train"][0]

    print(
        json.dumps(
            raw_sample,
            ensure_ascii=False,
            indent=2,
        )
    )


@app.cell
def _(dataset):
    for _split_name, _split_data in dataset.items():
        print(_split_name, _split_data.unique("gold_label"))


@app.cell
def _(dataset, pd):
    df = pd.concat(
        [
            split_data.to_pandas().assign(split=split_name)
            for split_name, split_data in dataset.items()
        ],
        ignore_index=True,
    )

    df.head()
    return (df,)


@app.cell
def _(df, pd):
    label_counts = pd.crosstab(
        df["split"],
        df["gold_label"],
        margins=True,
        margins_name="Total",
    )

    label_counts
    return (label_counts,)


@app.cell
def _(df):
    LABEL_MAPPING = {
        "Supports": "SUPPORTED",
        "Refutes": "REFUTED",
        "Not_Enough_Information": "NEI",
    }

    normalized_labels = df["gold_label"].map(LABEL_MAPPING)

    assert normalized_labels.notna().all(), "Unknown or missing labels"

    df_eda = df.assign(verdict=normalized_labels)

    df_eda[["gold_label", "verdict"]].drop_duplicates()
    return (df_eda,)


@app.cell
def _(df_eda, pd):
    missing_summary = pd.DataFrame({
        "missing_count": df_eda.isna().sum(),
        "blank_count": df_eda.apply(
            lambda column: (
                column.astype("string")
                .str.strip()
                .eq("")
                .sum()
            )
        ),
    })

    missing_summary["invalid_count"] = (
        missing_summary["missing_count"]
        + missing_summary["blank_count"]
    )

    missing_summary["invalid_pct"] = (
        missing_summary["invalid_count"]
        / len(df_eda)
        * 100
    ).round(4)

    missing_summary
    return (missing_summary,)


@app.cell
def _(dataset, df_eda, pd):
    duplicate_summary = pd.DataFrame([
        {
            "type": "pairID",
            "duplicate_count": df_eda.duplicated(
                subset=["pairID"]
            ).sum(),
        },
        {
            "type": "claim",
            "duplicate_count": df_eda.duplicated(
                subset=["claim"]
            ).sum(),
        },
        {
            "type": "sentenceID",
            "duplicate_count": df_eda.duplicated(
                subset=["sentenceID"]
            ).sum(),
        },
        {
            "type": "evidence",
            "duplicate_count": df_eda.duplicated(
                subset=["evidence"]
            ).sum(),
        },
        {
            "type": "claim_evidence_pair",
            "duplicate_count": df_eda.duplicated(
                subset=["claim", "evidence"]
            ).sum(),
        },
        {
            "type": "exact_source_record",
            "duplicate_count": df_eda.duplicated(
                subset=dataset["train"].column_names
            ).sum(),
        },
    ])

    duplicate_summary
    return (duplicate_summary,)


@app.cell
def _(df_eda):
    pair_label_counts = (
        df_eda
        .dropna(subset=["claim", "evidence"])
        .groupby(["claim", "evidence"])["verdict"]
        .nunique()
    )

    conflicting_pairs = pair_label_counts[
        pair_label_counts > 1
    ]

    print(
        "Conflicting claim-evidence pairs:",
        len(conflicting_pairs),
    )

    conflicting_pairs.head(10)
    return (conflicting_pairs,)


@app.cell
def _(df_eda, pd):
    text_lengths = pd.DataFrame({
        f"{column}_words": (
            df_eda[column]
            .astype("string")
            .str.split()
            .str.len()
        )
        for column in ["claim", "evidence", "context"]
    })

    length_summary = text_lengths.describe(
        percentiles=[0.5, 0.9, 0.95, 0.99]
    ).T.round(2)

    length_summary
    return length_summary, text_lengths


@app.cell
def _(plt, text_lengths):
    length_fig, length_axes = plt.subplots(
        1, 3,
        figsize=(15, 4),
    )

    for _axis, _column in zip(
        length_axes,
        text_lengths.columns,
    ):
        _axis.hist(
            text_lengths[_column].dropna(),
            bins=40,
            edgecolor="white",
        )

        _axis.set_title(_column)
        _axis.set_xlabel("Whitespace-separated units")
        _axis.set_ylabel("Frequency")

    length_fig.tight_layout()

    length_fig


@app.cell
def _(df_eda, text_lengths):
    longest_contexts = df_eda.loc[
        text_lengths["context_words"]
        .nlargest(5)
        .index,
        [
            "pairID",
            "sentenceID",
            "title",
            "claim",
            "evidence",
            "context",
        ],
    ].assign(
        context_words=text_lengths["context_words"]
    )

    longest_contexts


@app.cell
def _(SEED, df_eda):
    inspection_samples = (
        df_eda[df_eda["split"] == "dev"]
        .groupby("verdict", group_keys=False)
        .sample(n=3, random_state=SEED)
        [
            [
                "pairID",
                "claim",
                "evidence",
                "context",
                "verdict",
            ]
        ]
        .sort_values("verdict")
    )

    inspection_samples


@app.cell
def _(df_eda):
    pair_id_audit = (
        df_eda
        .groupby("pairID")
        .agg(
            record_count=("pairID", "size"),
            unique_claims=("claim", "nunique"),
            unique_evidence=("evidence", "nunique"),
            unique_verdicts=("verdict", "nunique"),
            unique_splits=("split", "nunique"),
        )
    )

    repeated_pair_ids = pair_id_audit[
        pair_id_audit["record_count"] > 1
    ]

    pair_id_summary = {
        "repeated_id_groups": len(repeated_pair_ids),
        "affected_records": int(
            repeated_pair_ids["record_count"].sum()
        ),
        "ids_with_different_claims": int(
            (repeated_pair_ids["unique_claims"] > 1).sum()
        ),
        "ids_with_different_evidence": int(
            (repeated_pair_ids["unique_evidence"] > 1).sum()
        ),
        "ids_with_different_verdicts": int(
            (repeated_pair_ids["unique_verdicts"] > 1).sum()
        ),
        "ids_across_splits": int(
            (repeated_pair_ids["unique_splits"] > 1).sum()
        ),
    }

    pair_id_summary
    return (pair_id_summary,)


@app.cell
def _(df_eda):
    df_audit = df_eda.assign(
        record_id=(
            df_eda["split"]
            + ":"
            + df_eda.groupby("split")
            .cumcount()
            .astype(str)
        )
    )

    assert df_audit["record_id"].is_unique

    df_audit[
        ["record_id", "pairID", "sentenceID", "verdict"]
    ].head()
    return (df_audit,)


@app.cell
def _(df_audit, pd):
    pair_suffixes = (
        df_audit["pairID"]
        .str.rsplit("_", n=1)
        .str[-1]
    )

    pair_label_hint = pair_suffixes.str[0]

    id_label_table = pd.crosstab(
        [
            df_audit["split"],
            pair_label_hint.rename("id_hint"),
        ],
        df_audit["verdict"],
        margins=True,
    )

    id_label_table
    return (id_label_table,)


@app.cell
def _(df_audit):
    sentence_mapping = (
        df_audit
        .groupby("sentenceID")
        .agg(
            unique_evidence=("evidence", "nunique"),
            unique_contexts=("context", "nunique"),
            unique_titles=("title", "nunique"),
        )
    )

    evidence_mapping = (
        df_audit
        .groupby("evidence")["sentenceID"]
        .nunique()
    )

    mapping_summary = {
        "unique_sentence_ids": df_audit["sentenceID"].nunique(),
        "unique_evidence_texts": df_audit["evidence"].nunique(),
        "unique_context_texts": df_audit["context"].nunique(),
        "unique_titles": df_audit["title"].nunique(),
        "unique_links": df_audit["link"].nunique(),
        "sentence_ids_with_multiple_evidence": int(
            (sentence_mapping["unique_evidence"] > 1).sum()
        ),
        "sentence_ids_with_multiple_contexts": int(
            (sentence_mapping["unique_contexts"] > 1).sum()
        ),
        "sentence_ids_with_multiple_titles": int(
            (sentence_mapping["unique_titles"] > 1).sum()
        ),
        "evidence_texts_with_multiple_ids": int(
            (evidence_mapping > 1).sum()
        ),
    }

    mapping_summary
    return (mapping_summary,)


@app.cell
def _(df_audit, pd):
    def inspect_split_overlap(frame, columns):
        records = []

        for column in columns:
            for left, right in [
                ("train", "dev"),
                ("train", "test"),
                ("dev", "test"),
            ]:
                left_values = set(
                    frame.loc[
                        frame["split"] == left, column
                    ]
                )

                right_rows = frame.loc[
                    frame["split"] == right, column
                ]

                right_values = set(right_rows)
                shared_values = left_values & right_values

                records.append({
                    "field": column,
                    "comparison": f"{left} -> {right}",
                    "shared_unique_values": len(shared_values),
                    "target_unique_values": len(right_values),
                    "target_unique_overlap_pct": round(
                        len(shared_values)
                        / len(right_values) * 100,
                        2,
                    ),
                    "target_row_overlap_pct": round(
                        right_rows.isin(left_values).mean() * 100,
                        2,
                    ),
                })

        return pd.DataFrame(records)


    overlap_summary = inspect_split_overlap(
        df_audit,
        [
            "pairID",
            "claim",
            "sentenceID",
            "evidence",
            "context",
            "title",
        ],
    )

    overlap_summary
    return (overlap_summary,)


@app.cell
def _(conflicting_pairs, df_audit):
    conflict_details = df_audit.merge(
        conflicting_pairs
        .reset_index()[["claim", "evidence"]],
        on=["claim", "evidence"],
        how="inner",
    )[
        [
            "record_id",
            "pairID",
            "sentenceID",
            "split",
            "claim",
            "evidence",
            "context",
            "gold_label",
            "annotator_labels",
        ]
    ]

    conflict_details


@app.cell
def _(df_audit, pd):
    corpus_candidates = pd.DataFrame([
        {
            "granularity": "Raw evaluation rows",
            "documents": len(df_audit),
        },
        {
            "granularity": "Unique sentence ID",
            "documents": df_audit["sentenceID"].nunique(),
        },
        {
            "granularity": "Unique evidence text",
            "documents": df_audit["evidence"].nunique(),
        },
        {
            "granularity": "Unique sentence ID + evidence",
            "documents": len(
                df_audit[
                    ["sentenceID", "evidence"]
                ].drop_duplicates()
            ),
        },
        {
            "granularity": "Unique context text",
            "documents": df_audit["context"].nunique(),
        },
        {
            "granularity": "Unique title + context",
            "documents": len(
                df_audit[
                    ["title", "context"]
                ].drop_duplicates()
            ),
        },
    ])

    corpus_candidates


@app.cell
def _(df_audit):
    train_corpus_source = df_audit[
        df_audit["split"] == "train"
    ]

    train_corpus_summary = {
        "unique_sentence_ids": int(
            train_corpus_source["sentenceID"].nunique()
        ),
        "unique_evidence_texts": int(
            train_corpus_source["evidence"].nunique()
        ),
        "unique_context_texts": int(
            train_corpus_source["context"].nunique()
        ),
        "unique_titles": int(
            train_corpus_source["title"].nunique()
        ),
    }

    train_corpus_summary
    return train_corpus_source, train_corpus_summary


@app.cell
def _(df_audit, pd):
    def exact_overlap(frame, source, target, columns):
        source_keys = set(
            frame.loc[
                frame["split"] == source, columns
            ].itertuples(index=False, name=None)
        )

        target_keys = list(
            frame.loc[
                frame["split"] == target, columns
            ].itertuples(index=False, name=None)
        )

        matched = sum(
            key in source_keys
            for key in target_keys
        )

        return {
            "fields": " + ".join(columns),
            "target": target,
            "matched_rows": matched,
            "total_rows": len(target_keys),
            "overlap_pct": round(
                matched / len(target_keys) * 100, 4
            ),
        }


    exact_overlap_summary = pd.DataFrame([
        exact_overlap(df_audit, "train", _target, _fields)
        for _target in ["dev", "test"]
        for _fields in [
            ["sentenceID", "evidence"],
            ["title", "context"],
            ["claim", "evidence"],
            ["claim", "evidence", "verdict"],
        ]
    ])

    exact_overlap_summary
    return (exact_overlap_summary,)


@app.cell
def _(SEED, df_audit):
    hop_samples = (
        df_audit[df_audit["split"] == "dev"]
        .groupby("verdict", group_keys=False)
        .sample(n=10, random_state=SEED)
        .sample(frac=1, random_state=SEED)
        .reset_index(drop=True)
        .assign(
            sample_id=lambda frame: [
                f"M{i + 1:03d}"
                for i in range(len(frame))
            ]
        )
    )

    hop_samples[
        ["sample_id", "claim"]
    ]
    return (hop_samples,)


@app.cell
def _(hop_samples):
    hop_review = hop_samples[
        [
            "sample_id",
            "claim",
            "evidence",
            "context",
        ]
    ]

    hop_review
    return (hop_review,)


@app.cell
def _(hop_samples):
    annotation_template = hop_samples[
        ["sample_id", "claim"]
    ].assign(
        requirement_count="",
        evidence_sufficient="",
        context_sufficient="",
        dependency="",
        bridge_entity="",
        hop_type="",
        notes="",
    )

    annotation_template


@app.cell
def _(hop_review, hop_samples, pd):
    # Frozen pilot_study.sample_mapping from viwikifc_dataset_exploration.json.
    # Keeping the reference here lets the notebook validate without a report upload.
    _expected_records = {
        "M001": "dev:1637",
        "M002": "dev:1627",
        "M003": "dev:166",
        "M004": "dev:648",
        "M005": "dev:387",
        "M006": "dev:1026",
        "M007": "dev:1429",
        "M008": "dev:1601",
        "M009": "dev:929",
        "M010": "dev:1383",
        "M011": "dev:1511",
        "M012": "dev:845",
        "M013": "dev:762",
        "M014": "dev:1742",
        "M015": "dev:2037",
        "M016": "dev:2023",
        "M017": "dev:442",
        "M018": "dev:895",
        "M019": "dev:1956",
        "M020": "dev:1062",
        "M021": "dev:428",
        "M022": "dev:1492",
        "M023": "dev:205",
        "M024": "dev:1800",
        "M025": "dev:1998",
        "M026": "dev:239",
        "M027": "dev:1206",
        "M028": "dev:1186",
        "M029": "dev:367",
        "M030": "dev:202",
    }
    _actual_records = dict(zip(hop_samples["sample_id"], hop_samples["record_id"], strict=True))
    if len(hop_samples) != 30 or not hop_samples["sample_id"].is_unique:
        raise ValueError("Expected 30 unique pilot sample IDs before merging annotations")
    if _actual_records != _expected_records:
        _mismatched = sorted(
            sample_id for sample_id in _expected_records.keys() | _actual_records.keys()
            if _actual_records.get(sample_id) != _expected_records.get(sample_id)
        )
        raise ValueError(f"Pilot sample-to-record mapping changed for: {', '.join(_mismatched)}")

    pilot_rows = [
        # ID, requirements, evidence sufficient,
        # context sufficient, hop type, notes

        ("M001", 1, "uncertain", "uncertain", "UNCERTAIN", "Fixed table ambiguity"),
        ("M002", 2, "uncertain", "uncertain", "UNCERTAIN", "Comparative wording"),
        ("M003", 1, "yes", "yes", "A", "Single classification relation"),
        ("M004", 2, "yes", "yes", "B", "Direct contradiction"),
        ("M005", 1, "no", "no", "UNCERTAIN", "Missing signing location"),
        ("M006", 1, "no", "uncertain", "UNCERTAIN", "Cycle reference ambiguity"),
        ("M007", 2, "uncertain", "uncertain", "UNCERTAIN", "Nominal election modality"),
        ("M008", 2, "yes", "yes", "B", "Two facts in one sentence"),
        ("M009", 3, "yes", "yes", "B", "Direct contradiction"),
        ("M010", 2, "no", "no", "UNCERTAIN", "Missing second requirement"),
        ("M011", 2, "no", "no", "UNCERTAIN", "Incomplete dialect information"),
        ("M012", 1, "uncertain", "uncertain", "UNCERTAIN", "Attribution ambiguity"),
        ("M013", 1, "uncertain", "uncertain", "UNCERTAIN", "Entity ambiguity"),
        ("M014", 1, "uncertain", "uncertain", "UNCERTAIN", "Geographical scope"),
        ("M015", 3, "yes", "yes", "B", "Contradicted mandatory requirement"),
        ("M016", 2, "yes", "yes", "B", "Two supported properties"),
        ("M017", 1, "no", "no", "UNCERTAIN", "Unsupported inference"),
        ("M018", 1, "no", "no", "UNCERTAIN", "Production versus consumption"),
        ("M019", 2, "uncertain", "uncertain", "UNCERTAIN", "Causality and temporal scope"),
        ("M020", 2, "no", "uncertain", "UNCERTAIN", "Purpose not established"),
        ("M021", 2, "yes", "yes", "B", "Two temporal properties"),
        ("M022", 1, "yes", "yes", "A", "Single semantic relation"),
        ("M023", 1, "yes", "yes", "A", "Direct contradiction"),
        ("M024", 1, "yes", "yes", "A", "Single classification relation"),
        ("M025", 3, "uncertain", "uncertain", "UNCERTAIN", "Temporal and language scope"),
        ("M026", 1, "no", "uncertain", "UNCERTAIN", "Purpose ambiguity"),
        ("M027", 2, "yes", "yes", "B", "Entity and time contradiction"),
        ("M028", 2, "yes", "yes", "B", "Translation volume contradiction"),
        ("M029", 1, "no", "no", "UNCERTAIN", "Different year and currency"),
        ("M030", 3, "uncertain", "uncertain", "UNCERTAIN", "Temporal scope and quantifier"),
    ]

    pilot_annotations = pd.DataFrame(
        pilot_rows,
        columns=[
            "sample_id",
            "requirement_count",
            "evidence_sufficient",
            "context_sufficient",
            "hop_type",
            "notes",
        ],
    )

    if not pilot_annotations["sample_id"].is_unique or (
        set(pilot_annotations["sample_id"]) != _expected_records.keys()
    ):
        raise ValueError("Draft annotations must cover all 30 verified pilot sample IDs")

    annotation_draft = hop_review.merge(
        pilot_annotations,
        on="sample_id",
        validate="one_to_one",
    ).assign(
        dependency=lambda frame: frame["hop_type"].map({
            "A": "no",
            "B": "no",
            "C": "no",
            "D": "yes",
            "UNCERTAIN": "uncertain",
        }),
        bridge_entity="",
        annotation_source="llm_assisted_draft",
        review_status="pending",
    )

    annotation_draft
    return (annotation_draft,)


@app.cell
def _(annotation_draft):
    pilot_summary = (
        annotation_draft["hop_type"]
        .value_counts()
        .reindex(
            ["A", "B", "C", "D", "UNCERTAIN"],
            fill_value=0,
        )
        .rename_axis("hop_type")
        .reset_index(name="count")
    )

    pilot_summary["percentage"] = (
        pilot_summary["count"]
        / len(annotation_draft)
        * 100
    ).round(2)

    pilot_summary
    return (pilot_summary,)


@app.cell
def _(annotation_draft, hop_samples, pd):
    pilot_evaluation = annotation_draft.merge(
        hop_samples[
            ["sample_id", "verdict"]
        ],
        on="sample_id",
        validate="one_to_one",
    )

    hop_verdict_table = pd.crosstab(
        pilot_evaluation["hop_type"],
        pilot_evaluation["verdict"],
    ).reindex(
        ["A", "B", "C", "D", "UNCERTAIN"],
        fill_value=0,
    )

    hop_verdict_table
    return (hop_verdict_table,)


@app.cell
def _(annotation_draft, mo):
    mo.download(
        data=annotation_draft.to_csv(
            index=False
        ).encode("utf-8-sig"),
        filename="viwikifc_hop_pilot_draft.csv",
        mimetype="text/csv",
        label="Download multi-hop annotation draft",
    )


@app.cell
def _(train_corpus_source):
    sentence_corpus = (
        train_corpus_source
        .groupby("evidence", sort=True)
        .agg(
            source_sentence_ids=(
                "sentenceID",
                lambda values: sorted(set(values)),
            ),
        )
        .reset_index()
        .rename(columns={"evidence": "text"})
        .assign(
            document_id=lambda frame: [
                f"S{i + 1:04d}"
                for i in range(len(frame))
            ]
        )
    )

    assert len(sentence_corpus) == 3812
    assert sentence_corpus["document_id"].is_unique
    assert sentence_corpus["text"].is_unique

    sentence_corpus.head()
    return (sentence_corpus,)


@app.cell
def _(df_audit, sentence_corpus):
    text_to_document_id = dict(
        zip(
            sentence_corpus["text"],
            sentence_corpus["document_id"],
        )
    )

    evaluation_manifest = (
        df_audit[
            df_audit["split"].isin(["dev", "test"])
        ]
        .assign(
            source_document_id=lambda frame: (
                frame["evidence"].map(text_to_document_id)
            )
        )
        [
            [
                "record_id",
                "split",
                "claim",
                "verdict",
                "source_document_id",
            ]
        ]
    )

    assert evaluation_manifest["record_id"].is_unique

    availability_summary = (
        evaluation_manifest
        .assign(
            available=lambda frame: (
                frame["source_document_id"].notna()
            )
        )
        .groupby("split")["available"]
        .agg(["sum", "count", "mean"])
    )

    availability_summary
    return (availability_summary,)


@app.cell
def _(df_audit, train_corpus_source):
    from sklearn.metrics import accuracy_score, f1_score

    majority_label = (
        train_corpus_source["verdict"]
        .value_counts()
        .idxmax()
    )

    test_gold = df_audit.loc[
        df_audit["split"] == "test",
        "verdict",
    ]

    majority_predictions = [
        majority_label
    ] * len(test_gold)

    majority_result = {
        "method": "B0_majority_class",
        "majority_label": majority_label,
        "num_samples": len(test_gold),
        "accuracy": accuracy_score(
            test_gold,
            majority_predictions,
        ),
        "macro_f1": f1_score(
            test_gold,
            majority_predictions,
            labels=["SUPPORTED", "REFUTED", "NEI"],
            average="macro",
            zero_division=0,
        ),
    }

    majority_result
    return (majority_result,)


@app.cell
def _(
    DATASET_ID,
    DATASET_REVISION,
    PAPER_REPORTED_TOTAL,
    SEED,
    actual_total,
    availability_summary,
    conflicting_pairs,
    datetime,
    duplicate_summary,
    exact_overlap_summary,
    hop_samples,
    hop_verdict_table,
    id_label_table,
    json,
    label_counts,
    length_summary,
    majority_result,
    mapping_summary,
    missing_summary,
    overlap_summary,
    pair_id_summary,
    pilot_summary,
    sentence_corpus,
    split_summary,
    sys,
    timezone,
    train_corpus_summary,
    version,
):
    def dataframe_to_json(frame):
        return json.loads(
            frame.to_json(
                orient="split",
                force_ascii=False,
            )
        )


    dataset_report = {
        "schema_version": 1,
        "report_kind": "dataset_exploration",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "seed": SEED,
            "paper_reported_total": PAPER_REPORTED_TOTAL,
            "actual_total": int(actual_total),
            "paper_count_difference": int(
                actual_total - PAPER_REPORTED_TOTAL
            ),
        },

        "environment": {
            "python": sys.version.split()[0],
            "datasets": version("datasets"),
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "marimo": version("marimo"),
            "scikit_learn": version("scikit-learn"),
        },

        "statistics": {
            "splits": dataframe_to_json(split_summary),
            "labels": dataframe_to_json(label_counts),
            "missing": dataframe_to_json(missing_summary),
            "duplicates": dataframe_to_json(duplicate_summary),
            "lengths": dataframe_to_json(length_summary),
            "conflicting_groups": len(conflicting_pairs),
        },

        "integrity": {
            "pair_id_audit": pair_id_summary,
            "id_label_table": dataframe_to_json(id_label_table),
            "evidence_mapping": mapping_summary,
            "split_overlap": dataframe_to_json(overlap_summary),
            "exact_overlap": dataframe_to_json(
                exact_overlap_summary
            ),
            "train_corpus": train_corpus_summary,
        },

        "pilot_study": {
            "sample_size": len(hop_samples),
            "split": "dev",
            "annotation_source": "llm_assisted_draft",
            "review_status": "pending",
            "summary": dataframe_to_json(pilot_summary),
            "hop_verdict_table": dataframe_to_json(
                hop_verdict_table
            ),
            "sample_mapping": dataframe_to_json(
                hop_samples[["sample_id", "record_id"]]
            ),
        },

        "candidate_corpus": {
            "source_split": "train",
            "granularity": "sentence",
            "deduplication": "exact_text",
            "document_count": len(sentence_corpus),
            "availability": dataframe_to_json(
                availability_summary
            ),
        },

        "majority_baseline": majority_result,

        "limitations": [
            "PairID encodes gold labels.",
            "PairID is not a unique record identifier.",
            "Source evidence mapping is not one-to-one.",
            "Cross-split claim and evidence overlap exists.",
            "Conflicting annotations exist.",
            "NEI is relative to the original evidence pair.",
            "Pilot annotation requires human review.",
            "Dependent multi-hop suitability is unverified.",
        ],
    }

    dataset_report
    return (dataset_report,)


@app.cell
def _(dataset_report, json, mo):
    mo.download(
        data=json.dumps(
            dataset_report,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8"),
        filename="viwikifc_dataset_exploration.json",
        mimetype="application/json",
        label="Download dataset exploration report",
    )


if __name__ == "__main__":
    app.run()
