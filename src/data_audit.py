"""Audit data quality, row-split reproducibility, and repeated survey profiles."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = "Diabetes_binary"
SPLIT_SEED = 42
UCI_SOURCE = "https://archive.ics.uci.edu/static/public/891/data.csv"
UCI_DOI = "https://doi.org/10.24432/C53919"
BINARY_COLUMNS = (
    TARGET, "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "DiffWalk", "Sex",
)
VALID_RANGES = dict.fromkeys(BINARY_COLUMNS, (0, 1))
VALID_RANGES.update({
    "BMI": (1, None), "GenHlth": (1, 5), "MentHlth": (0, 30), "PhysHlth": (0, 30),
    "Age": (1, 13), "Education": (1, 6), "Income": (1, 8),
})


def column_audit(raw):
    rows = []
    for column, (minimum, maximum) in VALID_RANGES.items():
        values = raw[column]
        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.ge(minimum) & numeric.mod(1).eq(0)
        if maximum is not None:
            valid &= numeric.le(maximum)
        rows.append({
            "Column": column,
            "Missing": int(values.isna().sum()),
            "Invalid present values": int((values.notna() & ~valid).sum()),
            "Observed minimum": numeric.min(),
            "Observed maximum": numeric.max(),
            "Accepted minimum": minimum,
            "Accepted maximum": maximum,
        })
    return pd.DataFrame(rows)


def matches_reference(reference, checked, columns):
    """Mark checked rows with an identical key in the reference, in checked order."""
    keys = reference[columns].drop_duplicates()
    joined = checked[columns].merge(keys, how="left", on=columns, indicator=True, validate="many_to_one")
    return joined["_merge"].eq("both").to_numpy()


def verify_split(raw, splits):
    all_rows = np.arange(len(raw))
    train, remainder = train_test_split(all_rows, test_size=0.30, random_state=SPLIT_SEED, stratify=raw[TARGET])
    validation, test = train_test_split(remainder, test_size=0.50, random_state=SPLIT_SEED,
                                        stratify=raw[TARGET].iloc[remainder])
    indices = {"train": train, "validation": validation, "test": test}
    return {
        name: bool(np.array_equal(raw.iloc[rows][splits[name].columns].to_numpy(), splits[name].to_numpy()))
        for name, rows in indices.items()
    }


def verify_source(raw, path):
    source = pd.read_csv(path)
    return {
        "source_url": UCI_SOURCE,
        "doi": UCI_DOI,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": len(source),
        "source_id_unique": bool(source["ID"].is_unique),
        "features_and_target_match_in_order": bool(np.array_equal(source[raw.columns].to_numpy(), raw.to_numpy())),
    }


def evaluate_profile_overlap(splits, features, results_dir):
    from src.evaluation import MODEL_DIR, load_held_out_test, predict_checkpoint, score_metrics, seeded_checkpoints

    inputs, targets = load_held_out_test()
    test = splits["test"]
    seen_in_train = matches_reference(splits["train"], test, features)
    seen_in_validation = matches_reference(splits["validation"], test, features)
    groups = {
        "All test rows": np.ones(len(test), dtype=bool),
        "Feature profile seen in training": seen_in_train,
        "Feature profile absent from training": ~seen_in_train,
        "Feature profile absent from train and validation": ~(seen_in_train | seen_in_validation),
    }
    rows = []
    seeds = (42, 43, 44)
    for model, filenames in seeded_checkpoints(seeds, include_centralized=True).items():
        for seed, filename in zip(seeds, filenames):
            scores = predict_checkpoint(MODEL_DIR / filename, inputs)
            for cohort, selected in groups.items():
                labels = targets[selected]
                rows.append({
                    "Model": model, "Seed": seed, "Test cohort": cohort,
                    "Rows": len(labels), "Positive rate": labels.mean(),
                    **score_metrics(labels, scores[selected]),
                })
    metrics = pd.DataFrame(rows)
    output = metrics.groupby(["Model", "Test cohort"], sort=False).mean(numeric_only=True).drop(columns="Seed")
    output["Rows"] = output["Rows"].astype(int)
    output.to_csv(results_dir / "profile_overlap_sensitivity.csv", float_format="%.8f")
    print(output[["Rows", "Positive rate", "F1", "ROC-AUC", "PR-AUC"]].to_string(float_format="{:.4f}".format))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uci-csv", type=Path, help="Optional official UCI data.csv for source verification.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model sensitivity to repeated profiles.")
    args = parser.parse_args()

    raw_path = PROJECT_ROOT / "data" / "diabetes.csv"
    raw = pd.read_csv(raw_path)
    features = [column for column in raw.columns if column != TARGET]
    if set(raw.columns) != set(VALID_RANGES):
        raise ValueError("The local dataset columns do not match the expected survey schema.")
    full_key = features + [TARGET]
    splits = {name: pd.read_csv(PROJECT_ROOT / "data" / "processed" / f"{name}.csv")
              for name in ("train", "validation", "test")}
    columns = column_audit(raw)
    overlaps = []
    for reference, checked in combinations(splits, 2):
        earlier, later = splits[reference], splits[checked]
        overlaps.append({
            "reference": reference,
            "checked": checked,
            "checked_rows": len(later),
            "checked_rows_with_matching_features": int(matches_reference(earlier, later, features).sum()),
            "checked_rows_with_matching_features_and_target": int(matches_reference(earlier, later, full_key).sum()),
        })

    summary = {
        "raw_rows": len(raw),
        "features": len(features),
        "raw_file_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "missing_cells": int(columns["Missing"].sum()),
        "invalid_present_cells": int(columns["Invalid present values"].sum()),
        "positive_rows": int(raw[TARGET].eq(1).sum()),
        "raw_repeat_counts": {
            "extra_matching_rows_features_and_target": int(raw.duplicated(full_key).sum()),
            "extra_matching_rows_features_only": int(raw.duplicated(features).sum()),
            "feature_profiles_with_both_target_labels": int(raw.drop_duplicates(full_key).duplicated(features).sum()),
        },
        "splits": {name: {"rows": len(frame), "positive": int(frame[TARGET].eq(1).sum())}
                   for name, frame in splits.items()},
        "split_seed": SPLIT_SEED,
        "stored_splits_match_reconstructed_raw_rows": verify_split(raw, splits),
        "split_feature_overlaps": overlaps,
        "interpretation": "Identical survey answers can appear on separate source rows.",
    }
    if args.uci_csv:
        summary["source_verification"] = verify_source(raw, args.uci_csv)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    columns.to_csv(results_dir / "data_audit_columns.csv", index=False)
    (results_dir / "data_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.evaluate:
        evaluate_profile_overlap(splits, features, results_dir)


if __name__ == "__main__":
    main()
