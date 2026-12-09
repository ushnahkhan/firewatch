"""Export the registered detector and baseline to ONNX and upload them to the same MLflow runs.

The API serves the ONNX files with onnxruntime (no torch), so the container fits in 512 MB.
For each of firewatch-detector / firewatch-baseline the served version is picked exactly as the
API does (alias "staging", else the newest version); its torch weights are downloaded,
exported, checked against torch on a random input, and uploaded as onnx/model.onnx +
onnx/meta.json to that version's run.

Usage (MLflow env vars set, requirements-model.txt + onnxruntime installed):
  python -m src.tracking.export_onnx
  python -m src.tracking.export_onnx --only detector --out exported/   (also keeps a local copy)
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from src.api import model as serving

ARTIFACT = "onnx"


def _download_torch_weights(client, name: str, dst: Path):
    import mlflow

    reg = serving.REGISTERED[name]
    mv = serving.resolve_version(client, reg)
    folder = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="registered_model",
                                                 dst_path=str(dst))
    path = serving._find(Path(folder), serving._weights_patterns(name))
    if path is None:
        sys.exit(f"no torch weights in registered_model/ of run {mv.run_id} ({reg} v{mv.version})")
    print(f"{reg} v{mv.version} (run {mv.run_id}): {path.name}")
    return mv, path


def export_detector(weights: Path, out: Path) -> None:
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    onnx_path = Path(yolo.export(format="onnx", imgsz=640, opset=12, dynamic=False, simplify=False))
    shutil.copy(onnx_path, out / "model.onnx")
    names = {str(k): v for k, v in yolo.names.items()}
    (out / "meta.json").write_text(json.dumps({"names": names, "imgsz": 640}, indent=2))

    # parity: raw network output from torch vs onnxruntime on the same input
    import torch
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    with torch.no_grad():
        ref = yolo.model.float().eval()(torch.from_numpy(x))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
    got = serving._ort_session(out / "model.onnx").run(None, {"images": x})[0]
    _check(ref, got, "detector")


def export_baseline(weights: Path, out: Path) -> None:
    import torch

    net = torch.load(str(weights), map_location="cpu", weights_only=False)
    if isinstance(net, dict):  # plain state_dict
        from torchvision.models import mobilenet_v3_small
        m = mobilenet_v3_small(weights=None)
        m.classifier[3] = torch.nn.Linear(m.classifier[3].in_features, len(serving.BASELINE_CLASSES))
        m.load_state_dict(net)
        net = m
    net.eval()
    x = torch.randn(1, 3, 224, 224)
    torch.onnx.export(net, x, str(out / "model.onnx"), input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    (out / "meta.json").write_text(json.dumps({"classes": serving.BASELINE_CLASSES, "size": 224,
                                               "mean": serving.MEAN, "std": serving.STD}, indent=2))
    with torch.no_grad():
        ref = net(x).numpy()
    got = serving._ort_session(out / "model.onnx").run(None, {"input": x.numpy()})[0]
    _check(ref, got, "baseline")


def _check(ref: np.ndarray, got: np.ndarray, name: str) -> None:
    diff = float(np.abs(ref - got).max())
    print(f"{name}: torch vs onnxruntime max abs diff {diff:.2e}")
    if ref.shape != got.shape or not np.allclose(ref, got, atol=1e-3, rtol=1e-3):
        sys.exit(f"{name}: ONNX output does not match torch (shape {got.shape} vs {ref.shape}); not uploading")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=serving.MODEL_NAMES)
    ap.add_argument("--out", help="also keep the exported files under this folder (<out>/<name>/)")
    ap.add_argument("--no-upload", action="store_true", help="export and check only")
    args = ap.parse_args()

    import os
    if not os.getenv("MLFLOW_TRACKING_URI"):
        sys.exit("set MLFLOW_TRACKING_URI / USERNAME / PASSWORD first")
    from mlflow import MlflowClient
    client = MlflowClient()

    for name in [args.only] if args.only else serving.MODEL_NAMES:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mv, weights = _download_torch_weights(client, name, tmp / "torch")
            out = tmp / ARTIFACT
            out.mkdir()
            (export_detector if name == "detector" else export_baseline)(weights, out)
            if args.out:
                keep = Path(args.out) / name
                keep.mkdir(parents=True, exist_ok=True)
                for f in out.iterdir():
                    shutil.copy(f, keep / f.name)
                print(f"{name}: local copy in {keep}")
            if not args.no_upload:
                client.log_artifacts(mv.run_id, str(out), artifact_path=ARTIFACT)
                print(f"{name}: uploaded {ARTIFACT}/model.onnx to run {mv.run_id}")


if __name__ == "__main__":
    main()
