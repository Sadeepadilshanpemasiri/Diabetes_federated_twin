
import json
from pathlib import Path
import torch
import joblib

from flwr.app import ArrayRecord, ConfigRecord, Context
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg

from src.federated_model import DiabetesMLP, federated_checkpoint_name
from src.prepare_partitions import NUM_CLIENTS, PARTITION_DIR


app = ServerApp()


@app.main()
def main(grid, context: Context):

    print("\n======================================")
    print(" DIABETES FEDERATED LEARNING SERVER")
    print("======================================")

    # Read experiment configuration.
    num_rounds = int(context.run_config["num-server-rounds"])

    learning_rate = float(
        context.run_config["learning-rate"]
    )

    partition_type = context.run_config["partition-type"]
    seed = int(context.run_config["seed"])
    experiment_dir = Path(context.run_config.get("experiment-dir", "."))
    model_dir = experiment_dir / "models"
    metadata_path = experiment_dir / PARTITION_DIR / "training_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError("Run python -m src.prepare_partitions before training.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    # Determine input size from the existing scaler.
    scaler = joblib.load(model_dir / "scaler.joblib")
    input_size = int(scaler.n_features_in_)

    # Initialize global model.
    torch.manual_seed(seed)
    global_model = DiabetesMLP(input_size)

    initial_arrays = ArrayRecord(
        global_model.state_dict()
    )

    # Configure FedAvg.
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=0.0,
        min_train_nodes=NUM_CLIENTS,
        min_available_nodes=NUM_CLIENTS
    )

    print(f"Clients: {NUM_CLIENTS}")
    print(f"Rounds: {num_rounds}")
    print(f"Partition: {partition_type}")
    print(f"Training seed: {seed}")
    print("Aggregation: FedAvg")

    # Start federated training.
    result = strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord({
            "lr": learning_rate,
            "pos-weight": metadata["pos_weight"],
            "seed": seed,
        }),
        num_rounds=num_rounds
    )

    # Save final global model.
    model_dir.mkdir(exist_ok=True)
    output_path = model_dir / federated_checkpoint_name(partition_type, seed)

    final_state = result.arrays.to_torch_state_dict()

    torch.save(
        final_state,
        output_path
    )

    print("\n======================================")
    print(" FEDERATED TRAINING COMPLETED")
    print("======================================")
    print(f"Final model saved: {output_path}")
