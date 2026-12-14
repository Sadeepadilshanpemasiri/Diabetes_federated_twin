"""Estimate held-out uncertainty for the fixed centralized and federated checkpoints."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import (
    PROJECT_ROOT,
    THRESHOLD,
    load_held_out_test,
    predict_checkpoint,
    score_metrics,
    seeded_checkpoints,
)
from src.prepare_grouped_split import feature_profile_groups


SEEDS = (42, 43, 44)
RESAMPLE_SEED = 42
INTERVAL_PERCENTILES = (2.5, 97.5)


def mean_seed_metrics(targets, predictions):
    """Average metrics over checkpoints, with one row per training setup."""
    return np.array([
        [list(score_metrics(targets, scores).values()) for scores in model_predictions]
        for model_predictions in predictions
    ]).mean(axis=1)


def stratified_samples(targets, count, rng):
    """Draw with replacement while preserving the observed class counts."""
    negative = np.flatnonzero(targets == 0)
    positive = np.flatnonzero(targets == 1)
    if not len(negative) or not len(positive) or len(negative) + len(positive) != len(targets):
        raise ValueError("The held-out test set must contain both binary classes.")
    for _ in range(count):
        yield np.concatenate((rng.choice(negative, len(negative)), rng.choice(positive, len(positive))))


def stratified_profile_samples(targets, group_ids, count, rng):
    """Resample whole profiles within negative-only, positive-only and mixed strata."""
    order = np.argsort(group_ids, kind="stable")
    boundaries = np.flatnonzero(np.diff(group_ids[order])) + 1
    profile_rows = np.split(order, boundaries)
    starts = np.r_[0, boundaries]
    sorted_labels = targets[order]
    composition = np.minimum.reduceat(sorted_labels, starts) + np.maximum.reduceat(sorted_labels, starts)
    strata = [np.flatnonzero(composition == label) for label in (0, 1, 2)]

    for _ in range(count):
        chosen = np.concatenate([rng.choice(stratum, len(stratum)) for stratum in strata])
        yield np.concatenate([profile_rows[index] for index in chosen])


def interval_table(labels, label_column, metric_names, estimates, replicates):
    lower, upper = np.percentile(replicates, INTERVAL_PERCENTILES, axis=0)
    return pd.DataFrame([
        {
            label_column: label,
            "Metric": name,
            "Estimate": estimates[i, j],
            "Lower 95%": lower[i, j],
            "Upper 95%": upper[i, j],
        }
        for i, label in enumerate(labels)
        for j, name in enumerate(metric_names)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--group-profiles", action="store_true", help="Resample identical-feature groups together.")
    args = parser.parse_args()
    if args.resamples < 2:
        parser.error("Provide at least two resamples.")

    experiment = args.experiment_dir.resolve()
    model_dir = experiment / "models"
    inputs, targets = load_held_out_test(experiment)
    checkpoints = seeded_checkpoints(SEEDS, include_centralized=True)
    predictions = np.array([
        [predict_checkpoint(model_dir / filename, inputs) for filename in filenames]
        for filenames in checkpoints.values()
    ])
    metric_names = list(score_metrics(targets, predictions[0, 0]))
    estimates = mean_seed_metrics(targets, predictions)
    replicates = np.empty((args.resamples, *estimates.shape))
    rng = np.random.default_rng(RESAMPLE_SEED)
    if args.group_profiles:
        test = pd.read_csv(experiment / "data" / "processed" / "test.csv")
        groups = feature_profile_groups(test)
        samples = stratified_profile_samples(targets, groups.to_numpy(), args.resamples, rng)
    else:
        samples = stratified_samples(targets, args.resamples, rng)
    for index, rows in enumerate(samples, start=1):
        replicates[index - 1] = mean_seed_metrics(targets[rows], predictions[:, :, rows])
        if index % 100 == 0:
            print(f"Completed {index}/{args.resamples} paired resamples", flush=True)

    names = list(checkpoints)
    model_intervals = interval_table(names, "Model", metric_names, estimates, replicates)
    pairs = list(combinations(range(len(names)), 2))
    reference, compared = np.array(pairs).T
    paired_intervals = interval_table(
        [f"{names[j]} minus {names[i]}" for i, j in pairs],
        "Comparison",
        metric_names,
        estimates[compared] - estimates[reference],
        replicates[:, compared] - replicates[:, reference],
    )

    results_dir = experiment / "results"
    results_dir.mkdir(exist_ok=True)
    model_intervals.to_csv(results_dir / "bootstrap_model_intervals.csv", index=False, float_format="%.8f")
    paired_intervals.to_csv(results_dir / "bootstrap_model_differences.csv", index=False, float_format="%.8f")
    method = {
        "method": "Paired stratified row bootstrap, percentile intervals",
        "resamples": args.resamples,
        "resampling_seed": RESAMPLE_SEED,
        "training_seeds": SEEDS,
        "model_checkpoints": checkpoints,
        "test_records": len(targets),
        "positive_test_records": int(targets.sum()),
        "threshold": THRESHOLD,
        "percentiles": INTERVAL_PERCENTILES,
        "estimand": "Mean of each metric over the three fixed checkpoints per training setup",
        "scope": "Held-out row sampling uncertainty conditional on the fitted models and observed class mix",
        "multiplicity": "Descriptive intervals without multiple-comparison adjustment",
    }
    if args.group_profiles:
        method.update({
            "method": "Paired stratified feature-profile cluster bootstrap, percentile intervals",
            "test_feature_profiles": int(groups.nunique()),
            "resampling_unit": "All rows sharing the same feature values",
            "strata": "Negative-only, positive-only and mixed-label feature profiles",
            "scope": "Held-out profile sampling uncertainty conditional on the fitted models and observed counts of profile strata",
        })
    (results_dir / "bootstrap_method.json").write_text(json.dumps(method, indent=2) + "\n", encoding="utf-8")
    print(paired_intervals.to_string(index=False, float_format="{:+.4f}".format))


if __name__ == "__main__":
    main()
