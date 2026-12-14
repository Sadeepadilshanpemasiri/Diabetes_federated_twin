
from pathlib import Path

import torch

from flwr.app import (
    ArrayRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict
)
from flwr.clientapp import ClientApp

from src.federated_model import DiabetesMLP
from src.federated_learning import (
    load_partition,
    train_local_model
)


app = ClientApp()


@app.train()
def train(msg: Message, context: Context):

    # Identify this simulated client.
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])

    # Read configuration.
    partition_type = context.run_config["partition-type"]
    batch_size = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])

    config = msg.content["config"]
    learning_rate = float(config["lr"])
    pos_weight = torch.tensor(float(config["pos-weight"]), dtype=torch.float32)
    round_offset = num_partitions * (int(config["server-round"]) - 1)
    shuffle_seed = int(config["seed"]) + round_offset + partition_id

    print(f"\nClient {partition_id}: Training started")

    # Load this client's local dataset.
    experiment_dir = Path(context.run_config.get("experiment-dir", "."))
    train_loader = load_partition(partition_id, partition_type, batch_size, shuffle_seed, experiment_dir)

    # Create model and load global parameters.
    model = DiabetesMLP(train_loader.dataset.tensors[0].shape[1])

    model.load_state_dict(
        msg.content["arrays"].to_torch_state_dict()
    )

    # Train locally.
    train_loss = train_local_model(
        model,
        train_loader,
        pos_weight,
        local_epochs,
        learning_rate
    )

    print(
        f"Client {partition_id}: "
        f"Training completed - Loss: {train_loss:.4f}"
    )

    # Send updated parameters to the server.
    model_record = ArrayRecord(model.state_dict())

    metrics = MetricRecord({
        "train_loss": float(train_loss),
        "num-examples": len(train_loader.dataset)
    })

    content = RecordDict({
        "arrays": model_record,
        "metrics": metrics
    })

    return Message(
        content=content,
        reply_to=msg
    )

