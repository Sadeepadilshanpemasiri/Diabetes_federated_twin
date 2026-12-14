
import torch.nn as nn


def centralized_checkpoint_name(seed=None):
    suffix = "" if seed is None else f"_seed_{seed}"
    return f"centralized_model{suffix}.pth"


def federated_checkpoint_name(partition_type, seed):
    """Keep the original filename for the seed-42 experiment."""
    suffix = "" if seed == 42 else f"_seed_{seed}"
    return f"federated_model_{partition_type}{suffix}.pth"


class DiabetesMLP(nn.Module):
    """MLP architecture matching the centralized diabetes model."""

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)
