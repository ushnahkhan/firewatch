# FireWatch

FireWatch detects **fire and smoke** in camera images. Deliverable 1 builds the core ML pipeline end to end and makes it fully reproducible:

- a **baseline** image classifier (MobileNetV3-small: fire / smoke / normal),
- a **main model**, a YOLO-nano object detector that draws boxes around fire and smoke,
- data versioning with **DVC**, experiment tracking and a model registry with **MLflow**, both hosted on **DagsHub**.

Not in this deliverable: Docker, cloud deployment, REST APIs, monitoring.

- GitHub: https://github.com/ushnahkhan/firewatch
- DagsHub (data + MLflow): https://dagshub.com/ushnahkhan/firewatch
- MLflow tracking URI: `https://dagshub.com/ushnahkhan/firewatch.mlflow`

**Team:** Ushnah (repo, data, DVC), Ayesha (baseline model), Lamia (detector, MLflow, integration).

## Datasets

| Dataset | Source | Use |
|---|---|---|
| D-Fire | Kaggle `sayedgamal99/smoke-fire-detection-yolo` (about 21.5k images, YOLO boxes, own train/val/test split) | training and main test set |
| Simuletic CCTV | Kaggle `simuletic/cctv-smoke-and-fire-emergency-detection-dataset` (239 usable images, 48 scene variants) | separate domain test; also a small part of detector train/val |

FIRESENSE (Zenodo) is **not used** in this deliverable: its Zenodo record describes only per-video positive/negative labels (no bounding boxes are mentioned), so a detector cannot be scored on it with box metrics.

**Class map** (single source of truth: `configs/classes.yaml`): `0 = smoke`, `1 = fire`. This is D-Fire's own order. Simuletic labels are remapped **by class name** in `prepare_simuletic`, so its source order never matters.

## Folder structure

```
firewatch/
  README.md  .gitignore  dvc.yaml  dvc.lock  params.yaml  requirements.txt
  configs/classes.yaml          class map
  data/                         raw/ and processed/  (DVC-tracked, not in Git)
  src/data/                     ingest.py, validate.py, validate_stage.py, prepare.py,
                                simuletic.py, validate_simuletic.py, prepare_simuletic.py
  src/baseline/                 common.py, train.py, evaluate.py, register.py
  src/detector/                 train.py, evaluate.py        YOLO nano detector
  src/tracking/                 mlflow_utils.py, register.py MLflow helpers, detector registry
  src/compare.py                baseline vs detector table and plot
  notebooks/                    train_detector_colab.ipynb   (GPU run of the detector stages)
  reports/                      metrics, validation reports, plots
  models/                       weights (DVC-tracked, not in Git)
```

## Setup

```bash
git clone https://github.com/ushnahkhan/firewatch.git
cd firewatch
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

**Credentials are never committed.** Use these on your own machine only:

1. **Kaggle:** create a token (Kaggle > Settings > Create New Token) and save `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
2. **DagsHub token:** DagsHub > your avatar > Settings > Tokens. You must be a collaborator on the repo.
3. **DVC remote (already in `.dvc/config`); add your credentials locally:**
   ```bash
   dvc remote modify origin --local auth basic
   dvc remote modify origin --local user <your-dagshub-username>
   dvc remote modify origin --local password <your-dagshub-token>
   ```
   `--local` writes to `.dvc/config.local`, which Git ignores.
4. **MLflow** (set in each terminal that trains or evaluates):
   ```bash
   export MLFLOW_TRACKING_URI=https://dagshub.com/ushnahkhan/firewatch.mlflow
   export MLFLOW_TRACKING_USERNAME=<your-dagshub-username>
   export MLFLOW_TRACKING_PASSWORD=<your-dagshub-token>
   ```
   On Windows PowerShell use `$env:MLFLOW_TRACKING_URI="..."` and the same for the other two.

## How to run

**Data pipeline (reproduce from scratch):**

```bash
dvc repro
```

This runs `ingest`, `validate`, `validate_simuletic`, `prepare`, `prepare_simuletic`, then the baseline stages (`train_baseline`, `evaluate_baseline`), the detector stages (`train_detector`, `evaluate_detector`) and `compare`. `ingest` downloads D-Fire (about 2.8 GB) and Simuletic (about 330 MB) from Kaggle **only if they are missing**. Inspect the pipeline with `dvc status` and `dvc dag`.

**Getting the data without Kaggle:** `dvc pull` works, but the dataset is about 86,000 small files and DagsHub's free HTTP remote is slow for that (hours). Prefer `dvc repro`. If a pull or push shows 502 or timeout errors, rerun it with fewer parallel jobs: `dvc pull -j 4`.

**Baseline** (from the repo root, with the MLflow variables set):

```bash
python -m src.baseline.train
python -m src.baseline.evaluate
# second configuration for comparison:
python -m src.baseline.train --set baseline.lr=0.0003 --set baseline.run_name=lr3e-4 --set baseline.out_dir=models/baseline_lr3e-4
python -m src.baseline.evaluate --set baseline.out_dir=models/baseline_lr3e-4
# register the best run (chosen by validation F1) in the MLflow registry:
python -m src.baseline.register
```

Hyperparameters (image size, batch size, epochs, learning rate, seed, augmentation) live in `params.yaml` under `baseline:`. Use `baseline.subset_fraction` (for example `0.1`) to develop on a subset; run `1.0` for the full data. Use `baseline.num_workers=0` if data loading errors on your machine.

**Detector** (YOLOv8 nano; needs a GPU for the full data, see below):

```bash
dvc repro evaluate_detector          # = python -m src.detector.train, then python -m src.detector.evaluate
# second configuration for comparison:
python -m src.detector.train --set detector.lr0=0.002 --set detector.run_name=detector-lr2e-3 --set detector.out_dir=models/detector_lr2e-3
python -m src.detector.evaluate --set detector.out_dir=models/detector_lr2e-3
# register the best run (chosen by validation mAP@0.5:0.95) as firewatch-detector, stage Staging:
python -m src.tracking.register
# baseline vs detector table and plot (reports/comparison.md, reports/comparison.png):
dvc repro -s compare
```

`train_detector` fine-tunes `yolov8n.pt` on `data/processed/data.yaml` (D-Fire train/val plus the Simuletic train/val variants). Hyperparameters live in `params.yaml` under `detector:`; `detector.fraction` trains on a share of the train split for quick runs. `evaluate_detector` writes `reports/detector_metrics.json` with, for D-Fire test and Simuletic test:

- box metrics from Ultralytics validation: precision, recall, F1, mAP@0.5, mAP@0.5:0.95 (overall and per class);
- image-level metrics: each image is labelled fire / smoke / normal from its predicted boxes (confidence >= `detector.conf`) with the same rule as the baseline labels, so P / R / F1 are directly comparable with the baseline;
- inference time per image, batch size 1, on CPU.

Ultralytics' own MLflow callback is switched off. Runs are logged to the `firewatch-detector` experiment through `src/tracking/mlflow_utils.py` (per-epoch losses and validation mAP, final test metrics, plots and weights). Every helper is a no-op when `MLFLOW_TRACKING_URI` is not set.

**GPU run on Colab:** `notebooks/train_detector_colab.ipynb` clones the repo, downloads the data from Kaggle, runs the data and detector stages with `dvc repro evaluate_detector`, trains the second configuration, runs `compare`, registers the detector and pushes `models/detector` to the DagsHub DVC remote. It needs Colab secrets `KAGGLE_USERNAME`, `KAGGLE_KEY`, `DAGSHUB_USER` and `DAGSHUB_TOKEN`.

## Data validation

`validate` (D-Fire) and `validate_simuletic` fail the pipeline, with a JSON report in `reports/`, on: missing or orphan label files, unreadable images, label lines without 5 fields, invalid class ids, boxes outside 0 to 1 or with non-positive size, class-order mismatch against `configs/classes.yaml`, filename overlap between splits, and (Simuletic) a scene variant appearing in more than one split. Out-of-range D-Fire boxes are a warning below a small threshold (`max_bad_bbox_fraction`) and are cleaned in `prepare`.

What `prepare` does to D-Fire: 18 zero-size boxes are dropped and 379 boxes that overhang the image edge are clipped to the image. It also writes `baseline_labels.csv`: an image is `fire` if it has any fire box, else `smoke` if it has any smoke box, else `normal`.

One Simuletic image (`fire_detected_var16_img3`) has no label file; it is excluded via `data.simuletic_exclude` in `params.yaml` and listed in `reports/validation_simuletic.json`.

## Results

| Model | Test set | Precision | Recall | F1 | mAP@0.5 | Inference (ms) |
|---|---|---|---|---|---|---|
| Baseline (MobileNetV3-small) | D-Fire test | 0.775 | 0.798 | 0.772 | n/a | ~25 |
| Baseline (MobileNetV3-small) | Simuletic test | 0.831 | 0.817 | 0.824 | n/a | ~26 |
| Detector (YOLO nano) | D-Fire test | 0.922 | 0.902 | 0.911 | 0.733 | ~74 |
| Detector (YOLO nano) | Simuletic test | 1.000 | 0.967 | 0.983 | 0.846 | ~162 |

Baseline rows are the registered run `baseline-v1` (macro averages; Simuletic macro covers fire and smoke only because it has no `normal` images). Detector rows are the registered run `detector-lr2e-3` (`firewatch-detector`, stage Staging; chosen by validation mAP@0.5:0.95, 0.423 vs 0.405 for `detector-v1`). P / R / F1 are image-level (same labels and macro rule as the baseline), mAP@0.5 is box-level. Box-level P / R on D-Fire test: 0.720 / 0.674, mAP@0.5:0.95 0.413. `reports/comparison.md` is the output of the `compare` stage for the pipeline default `detector-v1` (lr0 0.01; D-Fire image F1 0.882, mAP@0.5 0.703). Inference is ms per image on CPU, batch size 1, but the baseline was timed on a laptop and the detector on a Colab CPU, so the speeds are not directly comparable.

## Known limits

- Simuletic is small and possibly staged or simulated: its test split is 50 images (30 fire, 20 smoke, no normal), so scores there are rough indications only.
- Fog vs smoke confusion and night scenes are known weak spots and are not addressed here.
- The baseline was trained on a 10% subset for 2 epochs on CPU to fit the time available; the settings are recorded in `params.yaml` and in each MLflow run. The two baseline configurations are within noise of each other.
- FIRESENSE was dropped (no bounding boxes).
- The detector was trained for 15 epochs on a Colab T4 GPU (full D-Fire train split); it has not been tuned further. Smoke is its weakest class: on D-Fire test 199 of 1,186 smoke images are predicted as normal.
- `dvc.lock` comes from the Linux (Colab) run. `.gitattributes` forces LF line endings so the hashes match on Windows too; outputs written by a pipeline run on Windows can still hash differently, so use Linux or Colab for `dvc repro`.
- `train_baseline` and `evaluate_baseline` were run directly, not through `dvc repro`, so they are not in `dvc.lock` yet and `dvc status` lists them.

## Git workflow

Branches `feat/data`, `feat/baseline`, `feat/detector`; changes go through pull requests reviewed by another member. No raw data, model weights, `.env` or tokens in Git (see `.gitignore`).

## FireWatch API and web app (Phase 2)

FireWatch serves the models behind a FastAPI service with a small web UI. It is a prototype, not a certified safety system.

> Status: the two models behind the API are placeholders (stubs) until the MLflow registry loader is connected in `src/api/model.py`. The API contract, alerts, history and UI are real.

### Run locally

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt
    python -m uvicorn src.api.main:app --port 8000

Open http://localhost:8000.

### Run with Docker

    docker compose up --build

Open http://localhost:8000. Detection history is kept in a Docker volume.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Upload page (detect, model selector, alert banner) |
| GET | `/history` | History page |
| GET | `/health` | Service status and model version |
| GET | `/models` | Available models (`baseline`, `detector`) |
| GET | `/api/history?limit=50` | Past detections as JSON, newest first |
| POST | `/predict?model=detector` | Multipart upload with field `file`; returns label, boxes, confidence, latency |

Example (PowerShell):

    curl.exe -F "file=@fire.png" "http://localhost:8000/predict?model=detector"

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.5` | Minimum confidence for a fire or smoke detection to raise an alert |
| `ALERT_WEBHOOK_URL` | unset | If set, each alert is also POSTed to this URL as JSON |
| `FIREWATCH_DB` | `firewatch_history.db` | SQLite file for detection history (Docker sets `/data/firewatch_history.db`) |
| `MLFLOW_TRACKING_*` | unset | Reserved for loading the registered model |

### Tests and CI

    pip install -r requirements-dev.txt
    python -m pytest -q

GitHub Actions lints, runs the tests, builds the Docker image, checks `/health` inside the container, and pushes the image to GHCR on every push to `main`.

### User guide

1. Open the app and click **Choose File** to pick a CCTV image.
2. Pick a model: **Detector** (finds fire and smoke with boxes) or **Baseline** (labels the whole image).
3. Click **Detect**. The badge shows the result: fire (red), smoke (grey) or normal (green).
4. A red **ALERT** banner appears when a fire or smoke detection passes the alert threshold. The alert is also written to the server log.
5. Open **History** to see past detections with time, file, model, result, confidence and whether an alert was raised.

Known limits: fog can look like smoke, night scenes are harder, and this is not a certified safety system.