"""Prepare a separate split that keeps identical survey profiles together."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_audit import PROJECT_ROOT, SPLIT_SEED, TARGET, matches_reference


DEFAULT_EXPERIMENT = PROJECT_ROOT / "experiments" / "grouped_profiles"


def feature_profile_groups(frame):
    features = frame.drop(columns=TARGET).columns.tolist()
    return frame.groupby(features, sort=False, dropna=False).ngroup()


def grouped_split(raw):
    features = raw.drop(columns=TARGET).columns.tolist()
    group = feature_profile_groups(raw)
    labels = raw.groupby(group, sort=False)[TARGET].agg(["min", "max"])
    strata = labels["min"] + labels["max"]
    train_ids, remainder_ids = train_test_split(
        labels.index, test_size=0.30, random_state=SPLIT_SEED, stratify=strata
    )
    validation_ids, test_ids = train_test_split(
        remainder_ids, test_size=0.50, random_state=SPLIT_SEED, stratify=strata.loc[remainder_ids]
    )
    return {
        name: raw.loc[group.isin(ids), features + [TARGET]].reset_index(drop=True)
        for name, ids in (("train", train_ids), ("validation", validation_ids), ("test", test_ids))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    experiment = parser.parse_args().experiment_dir.resolve()
    if experiment == PROJECT_ROOT:
        parser.error("Choose a separate directory for the grouped-split experiment.")

    raw = pd.read_csv(PROJECT_ROOT / "data" / "diabetes.csv")
    splits = grouped_split(raw)
    features = splits["train"].drop(columns=TARGET).columns.tolist()
    imputer = SimpleImputer(strategy="median").fit(splits["train"][features])
    prepared = {}
    for name, split in splits.items():
        frame = pd.DataFrame(imputer.transform(split[features]), columns=features)
        frame[TARGET] = split[TARGET]
        prepared[name] = frame

    overlaps = {
        f"{left} to {right}": int(matches_reference(prepared[left], prepared[right], features).sum())
        for left, right in combinations(prepared, 2)
    }
    if any(overlaps.values()):
        raise ValueError(f"Preprocessing produced cross-split feature matches: {overlaps}")

    data_dir = experiment / "data" / "processed"
    model_dir = experiment / "models"
    results_dir = experiment / "results"
    for folder in (data_dir, model_dir, results_dir):
        folder.mkdir(parents=True, exist_ok=True)
    for name, frame in prepared.items():
        frame.to_csv(data_dir / f"{name}.csv", index=False)

    scaler = StandardScaler().fit(prepared["train"][features].to_numpy())
    joblib.dump(imputer, model_dir / "imputer.joblib")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    audit = {
        "split_seed": SPLIT_SEED,
        "group_key": "All 21 raw survey features",
        "stratification": "Groups stratified by negative-only, positive-only, or mixed labels",
        "target_group_split": [0.70, 0.15, 0.15],
        "splits": {
            name: {"rows": len(frame), "positive": int(frame[TARGET].sum()),
                   "positive_rate": float(frame[TARGET].mean()),
                   "feature_groups": len(frame[features].drop_duplicates())}
            for name, frame in prepared.items()
        },
        "cross_split_feature_matches": overlaps,
        "preprocessing_fit": "Grouped training rows only",
    }
    (results_dir / "grouped_split_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
