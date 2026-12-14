"""Compare saved diabetes-status models on the same held-out test set."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.federated_model import DiabetesMLP, centralized_checkpoint_name, federated_checkpoint_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
TARGET = "Diabetes_binary"
THRESHOLD = 0.5
FEDERATED_MODES = {
    "IID FedAvg": "iid",
    "Non-IID FedAvg": "non-iid",
}


def predict_checkpoint(checkpoint, inputs):
    model = DiabetesMLP(inputs.shape[1])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()

    with torch.inference_mode():
        return torch.sigmoid(model(inputs)).numpy()


def score_metrics(targets, probabilities):
    predictions = probabilities >= THRESHOLD
    true_negatives, false_positives, _, _ = confusion_matrix(
        targets, predictions, labels=[0, 1]
    ).ravel()
    curve_precision, curve_recall, _ = precision_recall_curve(targets, probabilities)

    return {
        "Accuracy": accuracy_score(targets, predictions),
        "Precision": precision_score(targets, predictions, zero_division=0),
        "Recall": recall_score(targets, predictions, zero_division=0),
        "Specificity": true_negatives / (true_negatives + false_positives),
        "F1": f1_score(targets, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(targets, probabilities),
        "PR-AUC": auc(curve_recall, curve_precision),
    }


def evaluate_checkpoint(checkpoint, inputs, targets):
    return score_metrics(targets, predict_checkpoint(checkpoint, inputs))


def seeded_checkpoints(seeds, include_centralized):
    checkpoints = {}
    if include_centralized:
        checkpoints["Centralized"] = [centralized_checkpoint_name(seed) for seed in seeds]
    checkpoints.update({
        name: [federated_checkpoint_name(mode, seed) for seed in seeds]
        for name, mode in FEDERATED_MODES.items()
    })
    return checkpoints


def compare_seeds(seeds, inputs, targets, results_dir, include_centralized, model_dir=MODEL_DIR):
    checkpoints = seeded_checkpoints(seeds, include_centralized)
    rows = []
    for name, filenames in checkpoints.items():
        for seed, filename in zip(seeds, filenames):
            checkpoint = model_dir / filename
            scores = evaluate_checkpoint(checkpoint, inputs, targets)
            rows.append({"Model": name, "Seed": seed, **scores})

    results = pd.DataFrame(rows)
    metrics = results.columns.drop(["Model", "Seed"]).tolist()
    summary = results.groupby("Model", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric} {statistic}" for metric, statistic in summary.columns]
    summary.insert(0, "Runs", len(seeds))
    prefix = "comparison" if include_centralized else "federated"
    results.to_csv(results_dir / f"{prefix}_seed_metrics.csv", index=False, float_format="%.8f")
    summary.to_csv(results_dir / f"{prefix}_seed_summary.csv", float_format="%.8f")
    print(summary.to_string(float_format="{:.4f}".format))


def load_held_out_test(experiment_dir=PROJECT_ROOT):
    test = pd.read_csv(experiment_dir / "data" / "processed" / "test.csv")
    targets = test[TARGET].to_numpy()
    features = test.drop(columns=[TARGET]).to_numpy()
    scaler = joblib.load(experiment_dir / "models" / "scaler.joblib")
    inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    return inputs, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=PROJECT_ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--federated-seeds", type=int, nargs="+", help="Compare federated training repeats.")
    mode.add_argument("--all-model-seeds", type=int, nargs="+", help="Compare training repeats for all models.")
    args = parser.parse_args()
    seeds = args.all_model_seeds if args.all_model_seeds else args.federated_seeds
    if seeds and len(set(seeds)) < 2:
        parser.error("Provide at least two different seeds.")

    inputs, targets = load_held_out_test(args.experiment_dir)
    model_dir = args.experiment_dir / "models"
    results_dir = args.experiment_dir / "results"
    results_dir.mkdir(exist_ok=True)
    print(f"Held-out test records: {len(targets):,} | Classification threshold: {THRESHOLD}")

    if seeds:
        compare_seeds(list(dict.fromkeys(seeds)), inputs, targets, results_dir, bool(args.all_model_seeds), model_dir)
        return

    checkpoints = {"Centralized": centralized_checkpoint_name()}
    checkpoints.update({
        name: federated_checkpoint_name(mode, 42) for name, mode in FEDERATED_MODES.items()
    })

    results = pd.DataFrame.from_dict(
        {
            name: evaluate_checkpoint(model_dir / filename, inputs, targets)
            for name, filename in checkpoints.items()
        },
        orient="index",
    ).rename_axis("Model")

    output_path = results_dir / "model_comparison.csv"
    results.to_csv(output_path, float_format="%.8f")
    print(results.to_string(float_format="{:.4f}".format))
    print(f"Saved comparison to {output_path}")


if __name__ == "__main__":
    main()
