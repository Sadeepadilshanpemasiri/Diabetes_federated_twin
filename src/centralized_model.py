"""Train the centralized MLP baseline or reproducible seeded repeats."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import joblib
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Keep `python src/centralized_model.py` usable alongside the module entry point.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import PROJECT_ROOT, TARGET, evaluate_checkpoint
from src.federated_model import DiabetesMLP, centralized_checkpoint_name


EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001


def load_split(name, experiment_dir):
    split = pd.read_csv(experiment_dir / "data" / "processed" / f"{name}.csv")
    return split.drop(columns=TARGET).to_numpy(), split[TARGET].to_numpy()


def make_dataset(features, labels, scaler):
    inputs = torch.tensor(scaler.transform(features), dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.float32)
    return TensorDataset(inputs, targets)


def train_baseline(training, validation, seed, model_dir):
    generator = None
    if seed is not None:
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
    batches = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    train_inputs, train_targets = training.tensors
    val_inputs, val_targets = validation.tensors
    model = DiabetesMLP(train_inputs.shape[1])
    positives = train_targets.sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(train_targets) - positives) / positives)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for inputs, targets in batches:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_loss = criterion(model(val_inputs), val_targets).item()
        print(f"Epoch {epoch}/{EPOCHS} - Validation Loss: {validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch

    if best_state is None:
        raise ValueError("Training produced no finite validation loss.")
    checkpoint = model_dir / centralized_checkpoint_name(seed)
    torch.save(best_state, checkpoint)
    print(f"Saved {checkpoint.name} from epoch {best_epoch} (validation loss {best_loss:.4f})")
    return {"Seed": seed, "Best epoch": best_epoch, "Validation loss": best_loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", help="Save seeded runs with separate checkpoint names.")
    parser.add_argument("--experiment-dir", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    seeds = args.seeds
    experiment_dir = args.experiment_dir
    train_features, train_labels = load_split("train", experiment_dir)
    val_features, val_labels = load_split("validation", experiment_dir)
    model_dir = experiment_dir / "models"
    model_dir.mkdir(exist_ok=True)
    scaler_path = model_dir / "scaler.joblib"
    if seeds:
        scaler = joblib.load(scaler_path)
    else:
        scaler = StandardScaler().fit(train_features)
        joblib.dump(scaler, scaler_path)

    training = make_dataset(train_features, train_labels, scaler)
    validation = make_dataset(val_features, val_labels, scaler)
    if seeds:
        results = []
        for seed in dict.fromkeys(seeds):
            print(f"\nTraining centralized MLP with seed {seed}")
            results.append(train_baseline(training, validation, seed, model_dir))
        output = experiment_dir / "results" / "centralized_seed_training.csv"
        output.parent.mkdir(exist_ok=True)
        pd.DataFrame(results).to_csv(output, index=False, float_format="%.8f")
        print(f"Saved training summary to {output}")
        return

    train_baseline(training, validation, seed=None, model_dir=model_dir)
    test_features, test_labels = load_split("test", experiment_dir)
    inputs, _ = make_dataset(test_features, test_labels, scaler).tensors
    scores = evaluate_checkpoint(model_dir / centralized_checkpoint_name(), inputs, test_labels)
    print("\n========== CENTRALIZED MODEL RESULTS ==========")
    for metric, value in scores.items():
        print(f"{metric + ':':12} {value:.4f}")
    print("\nCentralized model training completed!")


if __name__ == "__main__":
    main()
