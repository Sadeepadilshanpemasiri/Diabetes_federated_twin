"""Run the grouped experiment and dashboard checks without changing the fitted models."""

from importlib.metadata import version
import json
import os
import platform
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.evaluation import PROJECT_ROOT, TARGET, evaluate_checkpoint, load_held_out_test, seeded_checkpoints
from src.prepare_grouped_split import DEFAULT_EXPERIMENT, feature_profile_groups


SEEDS = (42, 43, 44)
PACKAGES = (
    "torch", "numpy", "pandas", "scipy", "scikit-learn", "joblib", "flwr", "ray", "shap",
    "matplotlib", "streamlit", "altair", "uvicorn", "websockets",
)


def verify_splits():
    grouped = DEFAULT_EXPERIMENT / "data" / "processed"
    splits = [pd.read_csv(grouped / f"{name}.csv").assign(split=name)
              for name in ("train", "validation", "test")]
    combined = pd.concat(splits, ignore_index=True)
    profiles = feature_profile_groups(combined.drop(columns="split"))
    assert combined.groupby(profiles)["split"].nunique().eq(1).all(), "Feature profiles overlap across splits."
    raw = pd.read_csv(PROJECT_ROOT / "data" / "diabetes.csv", dtype=float)
    expected = pd.util.hash_pandas_object(raw[combined.columns.drop("split")], index=False).to_numpy()
    actual = pd.util.hash_pandas_object(combined.drop(columns="split"), index=False).to_numpy()
    np.testing.assert_array_equal(np.sort(actual), np.sort(expected), err_msg="Grouped rows differ from raw data.")
    train_rows = np.sort(pd.util.hash_pandas_object(splits[0].drop(columns="split"), index=False).to_numpy())
    for kind in ("iid", "non-iid"):
        clients = DEFAULT_EXPERIMENT / "data" / "partitions" / kind
        local = pd.concat([pd.read_csv(clients / f"client_{i}.csv") for i in range(5)])
        assert len(local) == len(splits[0]), f"Wrong client-row total for {kind}."
        local_rows = pd.util.hash_pandas_object(local, index=False).to_numpy()
        np.testing.assert_array_equal(np.sort(local_rows), train_rows, err_msg=f"Wrong rows in {kind} clients.")
    return len(splits[2]), int(splits[2][TARGET].sum())


def verify_saved_evaluation(test_rows, positive_test_rows):
    results = DEFAULT_EXPERIMENT / "results"
    metrics = pd.read_csv(results / "comparison_seed_metrics.csv").set_index(["Model", "Seed"])
    inputs, targets = load_held_out_test(DEFAULT_EXPERIMENT)
    checkpoints = seeded_checkpoints(SEEDS, include_centralized=True)
    assert len(metrics) == sum(map(len, checkpoints.values())), "Unexpected checkpoint count in evaluation."
    for model, filenames in checkpoints.items():
        for seed, filename in zip(SEEDS, filenames):
            actual = evaluate_checkpoint(DEFAULT_EXPERIMENT / "models" / filename, inputs, targets)
            for metric, value in actual.items():
                np.testing.assert_allclose(value, metrics.loc[(model, seed), metric], atol=1e-5,
                                           err_msg=f"Mismatch for {model}, seed {seed}, {metric}.")

    method = json.loads((results / "bootstrap_method.json").read_text(encoding="utf-8"))
    assert method["test_records"] == test_rows and method["positive_test_records"] == positive_test_rows
    assert method["resamples"] >= 2 and "test_feature_profiles" in method, "Missing grouped bootstrap run."
    intervals = pd.read_csv(results / "bootstrap_model_intervals.csv")
    assert len(intervals) == len(checkpoints) * len(metrics.columns)
    for row in intervals.itertuples(index=False, name=None):
        model, metric, estimate, lower, upper = row
        np.testing.assert_allclose(estimate, metrics.loc[model, metric].mean(), atol=1e-8)
        assert lower <= estimate <= upper, f"Unexpected interval for {model} {metric}."
    differences = pd.read_csv(results / "bootstrap_model_differences.csv")
    for comparison, metric, estimate, lower, upper in differences.itertuples(index=False, name=None):
        compared, reference = comparison.split(" minus ")
        expected = metrics.loc[compared, metric].mean() - metrics.loc[reference, metric].mean()
        np.testing.assert_allclose(estimate, expected, atol=2e-8)
        assert lower <= estimate <= upper, f"Unexpected paired interval for {comparison} {metric}."


def verify_dashboard():
    app_file = PROJECT_ROOT / "dashboard" / "app.py"
    with TemporaryDirectory(prefix="diabetes-dashboard-check-") as directory:
        history_path = Path(directory) / "history.sqlite3"
        with patch.dict(os.environ, {"DIABETES_TWIN_HISTORY_DB": str(history_path)}):
            app = AppTest.from_file(app_file, default_timeout=60).run()
            assert not app.exception and not app.error, "Dashboard did not load."
            initial = app.metric[0].value
            initial_shap = app.session_state["latest_explanation"][2].values.copy()
            app.number_input(key="feature_BMI").set_value(37)
            update = next(button for button in app.button if button.label == "Update prediction")
            update.click().run()
            assert not app.exception and not app.error, "Profile update failed."
            updated = app.metric[0].value
            assert updated != initial, "Model score did not change."
            assert not np.allclose(initial_shap, app.session_state["latest_explanation"][2].values)
            assert len(app.dataframe[0].value) == 2, "Profile history did not save exactly one update."

            reopened = AppTest.from_file(app_file, default_timeout=60)
            reopened.query_params["profile"] = app.query_params["profile"]
            reopened.run()
            assert not reopened.exception and not reopened.error, "Saved profile could not be opened."
            assert reopened.number_input(key="feature_BMI").value == 37 and reopened.metric[0].value == updated
            assert len(reopened.dataframe[0].value) == 2
    return {"synthetic_BMI_edit": [29, 37], "initial_score": initial, "updated_score": updated}


def main():
    test_rows, positive_test_rows = verify_splits()
    print("PASS: source rows, grouped split and both client allocations")
    verify_saved_evaluation(test_rows, positive_test_rows)
    print("PASS: nine model checkpoints and grouped bootstrap estimates")
    demo = verify_dashboard()
    print("PASS: dashboard prediction, SHAP, update history and profile reopening")
    output = DEFAULT_EXPERIMENT / "results" / "verification.json"
    record = {
        "status": "passed",
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "libraries": {package: version(package) for package in PACKAGES},
        "held_out_test_rows": test_rows,
        "verified_training_seeds": SEEDS,
        "dashboard_demo": demo,
    }
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved verification to {output}")


if __name__ == "__main__":
    main()
