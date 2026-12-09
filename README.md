# FireWatch

FireWatch detects **fire and smoke** in camera images. Deliverable 1 builds the core ML pipeline end to end and makes it fully reproducible:

- a **baseline** image classifier (MobileNetV3-small: fire / smoke / normal),
- a **main model**, a YOLO-nano object detector that draws boxes around fire and smoke,
- data versioning with **DVC**, experiment tracking and a model registry with **MLflow**, both hosted on **DagsHub**.

Phase 2 (API, Docker, CI/CD, monitoring, cloud deployment) is described in the last section.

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

**Baseline v2: hard negatives.** v1 (10% of D-Fire, 2 epochs) labelled 34% of D-Fire's normal test images as fire or smoke. It also raised alarms on everyday photos: a lotus scored "fire 0.99" and a neon street "smoke". D-Fire's normal images are mostly plain outdoor and CCTV scenes, so warm colours alone were enough to say fire. v2 is trained on the full D-Fire train split for 10 epochs, with random-crop augmentation, plus about 5,000 extra **normal** images built by `prepare_hardneg` (`src/data/hardneg.py`, settings in `params.yaml` `data.hardneg`):

- 20 images from each class of **Oxford Flowers102**, including lotus, marigold, sunflower and tiger lily (Oxford VGG, research use);
- 100 images from each of 30 **Places365** scene categories (validation set, 256 px; MIT CSAIL, research and education use): sunsets and sky, neon streets and markets, and settings full of orange or red objects such as car showrooms, gas stations and candy stores. Categories that can contain real fire, smoke or steam (volcano, campsite, kitchens, sauna, hot spring, industrial area and others) are refused in the code.

Each category is split 70/15/15 into train/val/test. `evaluate_baseline` adds a `hardneg_test` set and, for every set, a **false-alarm rate**: the share of truly normal images labelled fire or smoke. It is reported at argmax (`alarms_argmax`) and with the API's 0.60 threshold (`alarms_serving`). Train it on a Colab GPU with `notebooks/train_baseline_colab.ipynb`, which runs `dvc repro evaluate_baseline`, compares v1 and v2, registers v2 (`--model-dirs models/baseline`, alias `staging`), uploads the ONNX export and pushes to DVC. Don't let the register script compare v1 and v2 directly: v2's validation set includes the hard negatives, so the two validation F1 scores aren't comparable.

v2 results (Colab T4 run, MLflow run `669adea1`, registry version `firewatch-baseline` v2, alias `staging`):

| Test set | v1 | v2 |
|---|---|---|
| D-Fire test, macro-F1 | 0.772 | **0.949** |
| D-Fire test, normal images called normal | 66.2% | **97.2%** |
| D-Fire test, fire / smoke recall | 0.94 / 0.79 | 0.94 / 0.93 |
| D-Fire test, false alarms at 0.60 | n/a | 2.2% |
| hardneg test (756 flowers / scenes), false alarms at 0.60 | n/a | **0.8%** (6 images) |
| Simuletic test (50 images), macro-F1 | 0.824 | 0.732 |
| Simuletic test, fire recall | 0.83 | 0.53 |

On Simuletic, v2 calls 14 of the 30 fire images normal (see Known limits).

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
- Baseline v1 was trained on a 10% subset for 2 epochs on CPU; v2 (see "Baseline v2: hard negatives") replaces it.
- Baseline v2 is worse than v1 on Simuletic fire: 14 of its 30 fire images are predicted normal (fire recall 0.83 to 0.53). Simuletic is small and possibly synthetic, but this suggests the hard negatives made v2 cautious about unusual-looking fire.
- The baseline's 5.8 ms inference time in `reports/comparison.md` was measured in Colab, not on the same CPU as the detector's, so the two times are not comparable.
- FIRESENSE was dropped (no bounding boxes).
- The detector was trained for 15 epochs on a Colab T4 GPU (full D-Fire train split); it has not been tuned further. Smoke is its weakest class: on D-Fire test 199 of 1,186 smoke images are predicted as normal.
- `dvc.lock` comes from the Linux (Colab) run. `.gitattributes` forces LF line endings so the hashes match on Windows too; outputs written by a pipeline run on Windows can still hash differently, so use Linux or Colab for `dvc repro`.

## Git workflow

Branches `feat/data`, `feat/baseline`, `feat/detector`; changes go through pull requests reviewed by another member. No raw data, model weights, `.env` or tokens in Git (see `.gitignore`).

## FireWatch API, monitoring and deployment (Phase 2)

FireWatch serves the registered models behind a FastAPI service with a small web UI, Prometheus/Grafana monitoring, an Evidently drift check with a retraining hook, a Docker stack, GitHub Actions CI/CD and a free cloud deployment. It is a prototype, not a certified safety system.

![architecture](docs/architecture.png)

### What is in Phase 2

| Piece | Where |
|---|---|
| Inference API (`/predict`, `/health`, `/models`, `/api/history`, `/metrics`, `/drift`) and web UI | `src/api/` |
| Model loader: MLflow registry (`firewatch-detector`, `firewatch-baseline`, alias `staging` or newest version), local weights, stub fallback | `src/api/model.py` |
| Prometheus metrics, Grafana dashboard | `src/api/metrics.py`, `monitoring/` |
| Evidently drift check + retraining hook | `src/monitoring/drift.py`, `.github/workflows/retrain.yml` |
| Docker image and full stack | `Dockerfile`, `docker-compose.yml` |
| CI/CD (lint, pytest, build, smoke test, GHCR, deploy) | `.github/workflows/ci.yml` |
| Tests (41) | `tests/` |
| Report builder | `report/` |

### Run locally

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements-dev.txt
    python -m uvicorn src.api.main:app --port 8000

Without MLflow credentials the API serves placeholder (stub) models: their output is fixed (detector always "fire 0.90", baseline always "smoke 0.70") whatever the image, `/health` shows `"model_source": "stub"` and the upload page shows a yellow warning. To serve the real models, set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (see Setup above) and `pip install -r requirements-serve.txt`. To use weight files instead, set `FIREWATCH_WEIGHTS_DIR` to a folder holding `detector/model.onnx` and `baseline/model.onnx`, each with its `meta.json` (`.pt` / `.pth` files also work if torch is installed).

**Serving models (ONNX).** The API runs ONNX exports of both models on onnxruntime, without torch. The detector is about 12 MB and the baseline about 6 MB, and the whole service uses about 175 MB of RAM, so it fits on a 512 MB free instance. After registering a new model version, export it once (this needs `requirements-model.txt`, `onnxruntime` and the MLflow variables):

    python -m src.tracking.export_onnx            # both models; --only detector, --out exported/, --no-upload

The script picks the served version (alias `staging`, else the newest), checks that onnxruntime gives the same output as torch, and uploads `onnx/model.onnx` and `onnx/meta.json` to that version's MLflow run. The API downloads them at startup.

### Run the whole stack with Docker (one command)

    copy .env.example .env      (then fill in the MLflow variables)
    docker compose up --build

| Service | URL |
|---|---|
| API + web UI | http://localhost:8000 (Swagger at `/docs`) |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000, login `admin` / `admin`, dashboard "FireWatch service and model health" |

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` , `/history` | Upload page (model selector, alert banner), history page |
| GET | `/health` | Status, model version and source (`mlflow`, `local` or `stub`) |
| GET | `/models` | Available models (`baseline`, `detector`) |
| POST | `/predict?model=detector` | Multipart upload with field `file`; returns label, boxes, confidence, latency, and `scores` (each class's raw score before the decision `threshold`, so a normal result shows how close it came) |
| GET | `/api/history?limit=50` | Past detections as JSON |
| GET | `/metrics` | Prometheus metrics |
| GET | `/drift?trigger=false` | Run the Evidently drift check now; `trigger=true` also runs the retraining hook |
| GET | `/drift/report` | Latest Evidently HTML report |

Example: `curl -F "file=@fire.png" "http://localhost:8000/predict?model=detector"`

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MLFLOW_TRACKING_URI`, `_USERNAME`, `_PASSWORD` | unset | Where the registered models are loaded from |
| `FIREWATCH_WEIGHTS_DIR` | unset | Load weights from this folder instead of MLflow |
| `FIREWATCH_REQUIRE_REAL` | unset (Docker: `1`) | `1` = fail at startup if the real model cannot be loaded (no stub fallback) |
| `FIREWATCH_THREADS` | `1` | onnxruntime threads per model |
| `FIREWATCH_CONF_DETECTOR` | `0.40` | The detector's minimum box confidence; weaker boxes are dropped, so the image counts as normal (the offline evaluation used 0.25) |
| `FIREWATCH_CONF_BASELINE` | `0.60` | The baseline's minimum fire/smoke probability; less certain guesses count as normal |
| `ALERT_THRESHOLD` | `0.5` | Minimum confidence for an alert |
| `ALERT_WEBHOOK_URL` | unset | Each alert is also POSTed here as JSON |
| `FIREWATCH_DB` | `firewatch_history.db` | SQLite history (Docker: `/data/firewatch_history.db`) |
| `DRIFT_INTERVAL_SECONDS` | `0` (Docker: 3600, compose: 300) | Background drift check period |
| `DRIFT_WINDOW` | `50` | Predictions per window |
| `DRIFT_AUTO_TRIGGER` | `0` (Docker: 1) | Run the retraining hook when drift is found |
| `DRIFT_REFERENCE_CSV` | unset | Reference data (columns `top_confidence,n_detections,inference_ms,image_label`); default is the oldest window of the history |
| `GITHUB_TOKEN`, `GITHUB_REPOSITORY` | unset | If both set, the hook sends a `drift-detected` repository_dispatch that starts `retrain.yml` |

### Monitoring, drift and retraining

- **Service health (Prometheus/Grafana):** request count by path and status (error rate = 5xx share), request latency histogram, inference time, predictions per label, alerts, confidence distribution, loaded model version, and the last drift result.
- **Drift (Evidently):** `src/monitoring/drift.py` compares the newest `DRIFT_WINDOW` predictions with the reference on `top_confidence`, `n_detections`, `inference_ms` and `image_label`. Drift is declared when at least half the columns drift (K-S / chi-square, p < 0.05). The HTML report is at `/drift/report`. Run it by hand with `python -m src.monitoring.drift --trigger`.
- **Retraining hook:** on drift it writes `retrain_requested.json`, logs a WARNING and, if `GITHUB_TOKEN` is set, starts `.github/workflows/retrain.yml`, which opens an issue and lists the DVC stages. Training itself runs on a GPU through `notebooks/train_detector_colab.ipynb` (`dvc repro`, then `python -m src.tracking.register`); the API picks up the new `staging` model on restart.

### CI/CD

`.github/workflows/ci.yml` on every push: ruff lint, the pytest suite, Docker build and `/health` smoke test (placeholder models, since CI has no MLflow credentials); on `main` it also pushes `ghcr.io/ushnahkhan/firewatch` (tags `latest`, commit SHA) and deploys to the Hugging Face Space (needs the `HF_TOKEN` secret and `HF_SPACE` variable, see below).

### Deploy on Render (free web service)

1. Run `python -m src.tracking.export_onnx` once (see "Serving models" above), so that the registered runs hold `onnx/model.onnx`.
2. Render service **Environment**: add `MLFLOW_TRACKING_URI` (`https://dagshub.com/ushnahkhan/firewatch.mlflow`), `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (a DagsHub token).
3. The image sets `FIREWATCH_REQUIRE_REAL=1`. If the models cannot be loaded, the deploy fails and the reason is in the logs; the service never serves the placeholder models. Check `/health`: it should show `"model_source": "mlflow"` and a version ending in `-onnx`.
4. Render deploys the branch set under **Settings > Build & Deploy > Branch** (normally `main`). To try a feature branch first, switch that setting or create a second service for the branch.

### Deploy for free on Hugging Face Spaces

1. Create a free account at huggingface.co, then **New Space**: name `firewatch`, SDK **Docker**, hardware **CPU basic (free)**, visibility Public.
2. Space **Settings > Variables and secrets**: add secrets `MLFLOW_TRACKING_URI` (`https://dagshub.com/ushnahkhan/firewatch.mlflow`), `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (a DagsHub token); add variables `FIREWATCH_REQUIRE_REAL=1` and `DRIFT_INTERVAL_SECONDS=3600`. Optional: secrets `GITHUB_TOKEN` and variable `GITHUB_REPOSITORY=ushnahkhan/firewatch` for the retraining dispatch.
3. In HF: avatar > Settings > Access Tokens > new token with **Write** access.
4. In GitHub: repo **Settings > Secrets and variables > Actions**: secret `HF_TOKEN` (that token), variable `HF_SPACE` (`<hf-username>/firewatch`).
5. Push to `main` (or re-run the CI workflow). The deploy job pushes the Dockerfile and `src/` to the Space, which builds the image (about 10 to 15 minutes the first time).
6. Live URL: `https://<hf-username>-firewatch.hf.space`. Test with `/health`, `/docs` and the upload page.

Free-tier limits: the Space sleeps after 48 hours without traffic (it wakes on the next visit) and its disk is wiped on every restart, so the history database and drift reports reset. Prometheus and Grafana run in the local compose stack, not on the Space; on the Space use `/metrics`, `/drift` and `/drift/report`.

### Tests and user guide

    pip install -r requirements-dev.txt
    python -m pytest -q

1. Open the app, **Choose File**, pick a CCTV image.
2. Pick a model: **Detector** (boxes) or **Baseline** (whole-image label).
3. Click **Detect**: the badge shows fire, smoke or normal; a red **ALERT** banner appears above the threshold and the alert is logged.
4. **History** lists past detections; **Drift report** shows the latest Evidently report.

Known limits: fog can look like smoke, night scenes are harder, free hosting sleeps and forgets history, and this is not a certified safety system.
