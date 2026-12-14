"""Create the training files for the five simulated Flower clients."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "Diabetes_binary"
NUM_CLIENTS = 5
PARTITION_SEED = 42
PARTITION_DIR = Path("data/partitions")
POSITIVE_SHARES = {
    "iid": (0.20, 0.20, 0.20, 0.20, 0.20),
    "non-iid": (0.05, 0.10, 0.15, 0.25, 0.45),
}


def client_indices(labels, positive_shares):
    rng = np.random.default_rng(PARTITION_SEED)
    positive = rng.permutation(np.flatnonzero(labels == 1))
    negative = rng.permutation(np.flatnonzero(labels == 0))
    client_sizes = [len(group) for group in np.array_split(labels, NUM_CLIENTS)]

    positive_targets = len(positive) * np.asarray(positive_shares)
    positive_sizes = positive_targets.astype(int)
    remainder = len(positive) - positive_sizes.sum()
    largest_remainders = np.argsort(positive_sizes - positive_targets, kind="stable")
    positive_sizes[largest_remainders[:remainder]] += 1
    negative_sizes = np.asarray(client_sizes) - positive_sizes
    if (negative_sizes < 0).any():
        raise ValueError("Positive allocation exceeds a client's total capacity.")

    positive_groups = np.split(positive, np.cumsum(positive_sizes)[:-1])
    negative_groups = np.split(negative, np.cumsum(negative_sizes)[:-1])
    return [rng.permutation(np.concatenate((pos, neg)))
            for pos, neg in zip(positive_groups, negative_groups)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=Path("."))
    experiment = parser.parse_args().experiment_dir
    partition_dir = experiment / PARTITION_DIR
    train = pd.read_csv(experiment / "data" / "processed" / "train.csv")
    labels = train[TARGET].to_numpy()
    if set(labels) != {0, 1}:
        raise ValueError(f"Expected both binary classes in {TARGET}.")

    summary = []
    for partition_type, positive_shares in POSITIVE_SHARES.items():
        folder = partition_dir / partition_type
        folder.mkdir(parents=True, exist_ok=True)
        for client_id, indices in enumerate(client_indices(labels, positive_shares)):
            client_data = train.iloc[indices]
            positives = int(client_data[TARGET].sum())
            client_data.to_csv(folder / f"client_{client_id}.csv", index=False)
            summary.append({
                "partition_type": partition_type,
                "client_id": client_id,
                "rows": len(client_data),
                "negative": len(client_data) - positives,
                "positive": positives,
                "positive_rate": positives / len(client_data),
                "partition_seed": PARTITION_SEED,
            })

    positive_count = int(labels.sum())
    metadata = {"pos_weight": (len(labels) - positive_count) / positive_count}
    (partition_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    results_dir = experiment / "results"
    results_dir.mkdir(exist_ok=True)
    summary_table = pd.DataFrame(summary)
    summary_table.to_csv(results_dir / "client_partitions.csv", index=False)
    print(summary_table.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
