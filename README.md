# Diabetes Digital Twin

Group 11's research prototype uses a centralized MLP, two Flower FedAvg setups, and SHAP to compare diabetes-status models trained on public survey data. The Streamlit demo uses the grouped-split IID checkpoint from seed 42. Its profile edits are synthetic and its scores are intended for research demonstrations.

The survey data come from CDC BRFSS, curated by Alex Teboul and distributed as the [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) under CC0. This project uses the [UCI release](https://doi.org/10.24432/C53919), removes the row ID, and saves the experiment splits and client partitions.

## Run the demo on this computer

Open PowerShell in the project folder and run the dashboard using the Python 3.12 environment.

```powershell
.\.venv-flower\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open [the local dashboard](http://127.0.0.1:8501). Change the sample BMI from `29` to `37`, click **Update prediction**, and open **Update history**. The saved grouped checkpoint moved the score from `27.06%` to `39.62%` in this demonstration. The browser's full profile URL reopens the same local history.

Run the project checks from the same folder.

```powershell
.\.venv-flower\Scripts\python.exe -m src.verify_project
```

The check confirms that identical survey profiles stay within one split, both client allocations contain every training row, all nine checkpoints reproduce the metrics, and the dashboard updates SHAP and reopens its history. It tests history in a temporary database and records the verified environment in `experiments/grouped_profiles/results/verification.json`.

## Set up on another Windows computer

Use 64-bit Windows and install `uv`. The versioned requirements file records the environment used for verification, including Flower, Ray, PyTorch and Streamlit. [uv installation and Python setup](https://docs.astral.sh/uv/guides/install-python/)

```powershell
uv venv --python 3.12.16 .venv-flower
uv pip sync --python .\.venv-flower\Scripts\python.exe requirements-windows-py312.txt
uv pip install --python .\.venv-flower\Scripts\python.exe --no-deps -e .
. .\.venv-flower\Scripts\Activate.ps1
```

If `data/diabetes.csv` is missing, fetch the official UCI file, omit its row ID, and place the result in `data/`. [UCI CDC Diabetes Health Indicators](https://doi.org/10.24432/C53919)

```powershell
if (-not (Test-Path data/diabetes.csv)) {
    New-Item -ItemType Directory -Path data -Force | Out-Null
    $uciCsv = Join-Path ([System.IO.Path]::GetTempPath()) 'diabetes-uci-891.csv'
    Invoke-WebRequest -UseBasicParsing 'https://archive.ics.uci.edu/static/public/891/data.csv' -OutFile $uciCsv
    python -c "import pandas as pd, sys; pd.read_csv(sys.argv[1]).drop(columns='ID').astype(float).to_csv('data/diabetes.csv', index=False)" $uciCsv
}
```

With a full workspace copy, run the dashboard or project checks above. If the grouped data or checkpoints are missing, rebuild them below.

## Rebuild the grouped experiment

Run these commands from the project folder with `.venv-flower` active. Split generation fits the imputer and scaler on training data. Client rows, checkpoints and results go under `experiments/grouped_profiles/`.

```powershell
$experiment = 'experiments/grouped_profiles'
python -m src.prepare_grouped_split --experiment-dir $experiment
python -m src.prepare_partitions --experiment-dir $experiment

$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m src.centralized_model --experiment-dir $experiment --seeds 42 43 44
```

Train the six Flower checkpoints using the same client partitions. The local SuperLink uses its own working database in the user's local app data. The environment variables apply to the current PowerShell session. The first Flower run starts SuperLink with the active dependencies. Native Windows simulations use Ray's experimental backend. [Flower simulation documentation](https://flower.ai/docs/framework/1.28/en/how-to-run-simulations.html)

```powershell
$env:PYTHONUTF8 = '1'
$env:FLWR_HOME = Join-Path $env:LOCALAPPDATA 'diabetes-twin-flower'
$env:FLWR_LOCAL_SUPERLINK_HTTP_API_PORT = '39093'
$env:FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION = '1'
$flowerExperiment = (Resolve-Path $experiment).Path.Replace('\', '/')

foreach ($seed in 42, 43, 44) {
    foreach ($partition in 'iid', 'non-iid') {
        $log = Join-Path $experiment "results/federated_${partition}_seed_${seed}.log"
        flwr run . local --federation-config 'num-supernodes=5 init-args-num-cpus=2' `
            --run-config "experiment-dir='$flowerExperiment' partition-type='$partition' seed=$seed num-server-rounds=5" `
            --stream | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0 -or @(Select-String -Path $log -SimpleMatch 'Received 5 results and 0 failures').Count -ne 5) {
            throw "Check the Flower log at $log."
        }
    }
}
```

Generate the test metrics, grouped bootstrap intervals and SHAP results. The bootstrap runs 1,000 paired resamples and can take several minutes.

```powershell
python -m src.evaluation --experiment-dir $experiment --all-model-seeds 42 43 44
python -m src.bootstrap_evaluation --experiment-dir $experiment --group-profiles
python -m src.explainability --experiment-dir $experiment
python -m src.verify_project
```

## Supervisor review

- [Presentation PDF](<results/supervisor_review/Diabetes Digital Twin - Supervisor Review.pdf>)
- [Grouped experiment results note](<results/supervisor_review/Grouped Experiment - Results Note.pdf>)
- [Grouped metric summary](experiments/grouped_profiles/results/comparison_seed_summary.csv)
- [Paired bootstrap comparison chart](experiments/grouped_profiles/results/bootstrap_comparison.png)
