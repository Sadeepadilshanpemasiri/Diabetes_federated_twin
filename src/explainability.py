"""Produce global and individual SHAP explanations for the IID FedAvg model."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
import torch

from src.evaluation import PROJECT_ROOT, TARGET
from src.federated_model import DiabetesMLP, federated_checkpoint_name


BACKGROUND_ROWS = 100
GLOBAL_ROWS = 200
SAMPLE_SEED = 42
MODEL_SEEDS = (42, 43, 44)
PRIMARY_SEED = 42


class DiabetesExplainer:
    """Explain a saved model's positive-class logit on unscaled feature inputs."""

    def __init__(self, checkpoint, scaler, background):
        self.feature_names = background.columns.tolist()
        self.scaler = scaler
        model = DiabetesMLP(len(self.feature_names))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.network = model.network.eval()
        self.explainer = shap.DeepExplainer(self.network, self._transform(background))
        self.base_logit = float(np.asarray(self.explainer.expected_value).item())

    def _transform(self, rows):
        features = rows.loc[:, self.feature_names].to_numpy()
        return torch.tensor(self.scaler.transform(features), dtype=torch.float32)

    def explain(self, rows):
        """Return scores and attributions in logit units for a batch of profiles."""
        inputs = self._transform(rows)
        values = np.asarray(self.explainer.shap_values(inputs)).reshape(inputs.shape)
        with torch.inference_mode():
            logits = self.network(inputs).flatten()
            scores = torch.sigmoid(logits).numpy()

        np.testing.assert_allclose(self.base_logit + values.sum(axis=1), logits.numpy(), atol=1e-4)
        explanation = shap.Explanation(
            values=values,
            base_values=np.full(len(rows), self.base_logit),
            data=rows.loc[:, self.feature_names].to_numpy(),
            feature_names=self.feature_names,
        )
        return scores, explanation


def load_background(experiment_dir):
    train = experiment_dir / "data" / "processed" / "train.csv"
    return pd.read_csv(train).drop(columns=TARGET).sample(
        n=BACKGROUND_ROWS, random_state=SAMPLE_SEED
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=PROJECT_ROOT)
    experiment_dir = parser.parse_args().experiment_dir.resolve()
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    prepared = experiment_dir / "data" / "processed"
    model_dir = experiment_dir / "models"
    background = load_background(experiment_dir)
    global_rows = pd.read_csv(prepared / "test.csv").drop(columns=TARGET).sample(
        n=GLOBAL_ROWS, random_state=SAMPLE_SEED
    )
    output_dir = experiment_dir / "results" / "shap"
    output_dir.mkdir(parents=True, exist_ok=True)
    scaler = joblib.load(model_dir / "scaler.joblib")
    importance = pd.DataFrame(index=background.columns).rename_axis("Feature")

    original = global_rows.iloc[[0]].copy()
    edited = original.copy()
    edited["BMI"] += 1
    profiles = pd.concat([original, edited], ignore_index=True)

    for seed in MODEL_SEEDS:
        checkpoint = model_dir / federated_checkpoint_name("iid", seed)
        explainer = DiabetesExplainer(checkpoint, scaler, background)
        _, global_explanation = explainer.explain(global_rows)
        importance[f"Seed {seed}"] = np.abs(global_explanation.values).mean(axis=0)
        if seed == PRIMARY_SEED:
            scores, local = explainer.explain(profiles)
            base_logit = explainer.base_logit
            shap.plots.bar(global_explanation, max_display=10, show=False)
            plt.title(f"Global SHAP importance · IID FedAvg seed {PRIMARY_SEED}")
            plt.xlabel("Mean absolute SHAP contribution (logit units)")
            plt.savefig(output_dir / "global_importance.png", dpi=180, bbox_inches="tight")
            plt.close()
            shap.plots.waterfall(local[0], max_display=10, show=False)
            plt.title("Example profile · Positive-class model logit", pad=30)
            plt.savefig(output_dir / "local_explanation.png", dpi=180, bbox_inches="tight")
            plt.close()

    importance["Mean across seeds"] = importance.mean(axis=1)
    importance = importance.sort_values("Mean across seeds", ascending=False)
    importance.to_csv(output_dir / "global_importance.csv")

    local_values = pd.DataFrame({
        "Feature": local.feature_names,
        "Original value": local.data[0],
        "Edited value": local.data[1],
        "Original SHAP logit contribution": local.values[0],
        "Edited SHAP logit contribution": local.values[1],
    })
    order = local_values["Original SHAP logit contribution"].abs().sort_values(ascending=False).index
    local_values.loc[order].to_csv(output_dir / "local_explanation.csv", index=False)

    correlations = importance[[f"Seed {seed}" for seed in MODEL_SEEDS]].corr(method="spearman")
    metadata = {
        "method": "SHAP DeepExplainer",
        "model": "IID FedAvg",
        "experiment": str(experiment_dir.relative_to(PROJECT_ROOT))
        if experiment_dir.is_relative_to(PROJECT_ROOT) else experiment_dir.name,
        "primary_seed": PRIMARY_SEED,
        "explained_output": "Positive-class logit for Diabetes_binary = 1",
        "sample_seed": SAMPLE_SEED,
        "training_background_rows": BACKGROUND_ROWS,
        "held_out_global_rows": GLOBAL_ROWS,
        "global_importance": "Mean absolute SHAP contribution in logit units",
        "rank_spearman": {
            f"{left} and {right}": correlations.loc[left, right]
            for left, right in combinations(correlations.columns, 2)
        },
        "local_example": {
            "test_row_index_zero_based": int(original.index[0]),
            "background_base_logit": base_logit,
            "original_model_score": float(scores[0]),
            "edited_model_score": float(scores[1]),
            "edit": "BMI increased by 1 for an input-sensitivity check",
        },
    }
    (output_dir / "method.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(importance.head().to_string(float_format="{:.4f}".format))
    print(f"Example model score changed from {scores[0]:.4f} to {scores[1]:.4f}")
    print(f"Saved SHAP outputs to {output_dir}")


if __name__ == "__main__":
    main()
