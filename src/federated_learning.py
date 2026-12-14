from pathlib import Path

import joblib
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.prepare_partitions import PARTITION_DIR, TARGET


def load_partition(partition_id, partition_type, batch_size, seed, experiment_dir=Path(".")):
    """Read only the assigned client's rows and apply the shared scaler."""
    train_path = experiment_dir / PARTITION_DIR / partition_type / f"client_{partition_id}.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}. Run python -m src.prepare_partitions.")

    data = pd.read_csv(train_path)
    scaler = joblib.load(experiment_dir / "models" / "scaler.joblib")
    features = scaler.transform(data.drop(columns=[TARGET]).to_numpy())
    inputs = torch.tensor(features, dtype=torch.float32)
    targets = torch.tensor(data[TARGET].to_numpy(), dtype=torch.float32)
    dataset = TensorDataset(inputs, targets)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_local_model(model, train_loader, pos_weight, epochs, lr):
    """Train the model using one client's local data."""

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    model.train()

    total_loss = 0.0

    for epoch in range(epochs):

        epoch_loss = 0.0

        for batch_X, batch_y in train_loader:

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item() * len(batch_y)

        total_loss = epoch_loss / len(train_loader.dataset)

    return total_loss

