"""Builds the FireWatch Phase 2 report PDF (black and white, 4 pages).

Usage:  python report/build_report.py "<GroupRollNumbers>_Phase2_Report.pdf"
Reads report/report_config.json (roll numbers and URLs) and the screenshots in report/shots/.
Screenshots are converted to grayscale. A missing screenshot becomes a grey dashed "TO ADD" box,
so replace the file in report/shots/ (same name) and rebuild.
Needs:  pip install reportlab pillow
"""
import json
import os
import sys
import tempfile

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, Image, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(HERE, "shots")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "FireWatch_Phase2_Report.pdf")
CFG = json.load(open(os.path.join(HERE, "report_config.json"), encoding="utf-8"))
TMP = tempfile.mkdtemp()
W = A4[0] - 3.2 * cm
K, G = colors.black, colors.HexColor("#555555")

body = ParagraphStyle("body", fontName="Helvetica", fontSize=8.5, leading=10.8, spaceAfter=2.5, textColor=K)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=10, bulletIndent=0, spaceAfter=1)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=11, leading=13, spaceBefore=6, spaceAfter=2.5, textColor=K)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=20, spaceAfter=1, textColor=K)
sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5, leading=12, textColor=G, spaceAfter=3)
cap = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=7, leading=8.6, textColor=G, spaceBefore=1, spaceAfter=3)
cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=7.8, leading=9.6, textColor=K)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

# what a missing screenshot should contain
TO_ADD = {
    "live_ui.png": "Screenshot of the live deployed UI (browser with the onrender.com URL visible), after a successful detection.",
    "grafana.png": "Screenshot of the Grafana dashboard (docker compose up, http://localhost:3000).",
}


class Box(Flowable):
    def __init__(self, text, width, height=1.5 * cm):
        super().__init__()
        self.text, self.width, self.height = text, width, height

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setStrokeColor(G)
        c.setDash(3, 2)
        c.rect(0, 0, self.width, self.height, stroke=1, fill=0)
        c.setDash()
        p = Paragraph("<b>TO ADD:</b> " + self.text, cell)
        w, h = p.wrap(self.width - 10, self.height)
        p.drawOn(c, 5, (self.height - h) / 2)


def gray_copy(path, max_px=1600):
    im = PILImage.open(path).convert("L")
    if im.width > max_px:
        im = im.resize((max_px, int(im.height * max_px / im.width)))
    out = os.path.join(TMP, os.path.basename(path) + ".jpg")
    im.save(out, "JPEG", quality=85)
    return out, im.size


def shot(name, width, caption, max_h=None, box_h=1.5 * cm):
    path = os.path.join(SHOTS, name)
    if not os.path.exists(path):
        return [Box(TO_ADD.get(name, name), width, box_h), Paragraph(caption, cap)]
    p, (pw, ph) = gray_copy(path)
    h = width * ph / pw
    if max_h and h > max_h:
        width, h = width * max_h / h, max_h
    img = Image(p, width=width, height=h)
    img.hAlign = "LEFT"
    return [img, Paragraph(caption, cap)]


def row(*cells, widths):
    t = Table([list(cells)], colWidths=widths)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def link(url):
    return f'<link href="{url}"><u>{url}</u></link>'


def grid(rows, widths):
    data = [[Paragraph(c, cellb if i == 0 else cell) if isinstance(c, str) else c for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, K), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def b(text):
    return Paragraph(text, bullet, bulletText="-")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(G)
    canvas.drawString(1.6 * cm, 0.9 * cm, "FireWatch - Phase 2 report")
    canvas.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def val(value, pending):
    return Paragraph(link(value), cell) if value else Paragraph(f"<b>[TO ADD: {pending}]</b>", cell)


S = []
S.append(Paragraph("FireWatch: Phase 2 Report", title))
S.append(Paragraph("Productionizing the fire and smoke detection pipeline: API, containers, CI/CD, monitoring, cloud", sub))
rolls = CFG.get("roll_numbers") or "<b>[TO ADD: group roll numbers]</b>"
S.append(Paragraph(f"<b>Team:</b> {CFG['team']} &nbsp;&nbsp; <b>Group roll numbers:</b> {rolls}", body))
S.append(grid([
    ["Item", "Link"],
    ["GitHub repository (Phase 1 + 2)", val(CFG["github_url"], "")],
    ["DagsHub / MLflow server", val(CFG["dagshub_url"], "DagsHub URL")],
    ["Live deployed endpoint / UI", val(CFG["live_url"], "Render URL")],
    ["Container image (built and pushed by CI)", Paragraph("ghcr.io/ushnahkhan/firewatch (tags: latest, commit SHA)", cell)],
], [5.6 * cm, W - 5.6 * cm]))

S.append(Paragraph("1. Project summary", h1))
S.append(Paragraph(
    "FireWatch flags visible fire and smoke in CCTV images, shows the detection with a confidence score and raises a "
    "simulated alert. It is a prototype, not a certified safety system; the course focus is the MLOps pipeline. "
    "<b>Phase 1</b> built the data and model pipeline: DVC-versioned datasets (D-Fire for training, Simuletic CCTV as a "
    "separate domain test), a MobileNetV3-small baseline classifier and a YOLO-nano detector, tracked in MLflow on "
    "DagsHub and compared on precision, recall, mAP and inference time (<i>reports/comparison.md</i>; on D-Fire test the "
    "detector reaches image-level F1 0.88 against 0.77 for the baseline, at about 91 ms against 25 ms per image on CPU). "
    "<b>Phase 2</b> productionizes it: a FastAPI service (<i>/predict</i>, <i>/health</i>) with a web UI that loads the "
    "registered models from the MLflow registry; a Docker image and a docker-compose stack with Prometheus and Grafana; "
    "an Evidently drift check with a retraining hook; a GitHub Actions pipeline that lints, tests, builds, smoke-tests, "
    "publishes the image, and Render redeploys the free web service from main. Every change followed a feature-branch and "
    "pull-request workflow, reviewed and merged by a different member.", body))

S.append(Paragraph("2. Architecture", h1))
S.append(row(
    shot("architecture.png", 9.0 * cm, "Figure 1. Data/DVC storage, MLflow registry, CI/CD, serving container, monitoring and the retraining loop."),
    [Paragraph(
        "<b>Data and models.</b> DVC pipelines the datasets (remote on DagsHub); training runs on a Colab GPU and logs to "
        "MLflow; the best baseline and detector are registered as <i>firewatch-baseline</i> and <i>firewatch-detector</i> "
        "(alias <i>staging</i>).", body),
     Paragraph(
        "<b>Delivery.</b> A push to GitHub runs <i>ci.yml</i>: ruff, 41 pytest tests, Docker build and a /health smoke "
        "test; on main the image goes to GHCR, and Render rebuilds the same Dockerfile from "
        "the main branch (auto-deploy).", body),
     Paragraph(
        "<b>Serving.</b> The container downloads the registered models from MLflow at startup, answers /predict, stores "
        "every prediction in SQLite and exposes /metrics, /drift and /health.", body),
     Paragraph(
        "<b>Monitoring.</b> Prometheus scrapes /metrics and Grafana charts it. Evidently compares the newest "
        "predictions with a reference window; on drift the hook writes a flag file and sends a GitHub "
        "repository_dispatch that starts <i>retrain.yml</i>, which opens a retraining issue. The dashed arrow is the "
        "manual step: retrain on a GPU and register a new model version.", body)],
    widths=[9.3 * cm, W - 9.3 * cm]))

S.append(Paragraph("3. Inference API and web app", h1))
S.append(Paragraph(
    "FastAPI service in <i>src/api</i>. <i>load_model(name)</i> returns an object with <i>.version</i>, <i>.source</i> and "
    "<i>.predict(image)</i>. It loads the registered model from MLflow (alias <i>staging</i>, else the newest version), or "
    "weights from a local folder, and falls back to a stub only when nothing is configured; "
    "<i>FIREWATCH_REQUIRE_REAL=1</i> makes a load failure fatal and <i>/health</i> reports the model source, so a silent "
    "fallback is visible. Inference runs in a thread pool so it never blocks the event loop. <b>Alerts:</b> a fire or "
    "smoke detection at or above <i>ALERT_THRESHOLD</i> (0.5) writes a WARNING log and calls an optional webhook in a "
    "background task. <b>History:</b> every prediction (model, label, confidence, boxes, latency, alert flag) is stored in "
    "SQLite and shown on the history page.", body))
S.append(grid([
    ["Method", "Path", "Purpose"],
    ["GET", "/  and  /history", "Upload page (model selector, alert banner) and history page"],
    ["GET", "/health  /models", "Status, model version and source; available models (baseline, detector)"],
    ["POST", "/predict?model=detector", "Multipart image upload; returns label, boxes, confidence, latency, alert flag"],
    ["GET", "/metrics  /drift  /drift/report", "Prometheus metrics; run the Evidently drift check (trigger=true runs the retraining hook); latest HTML report"],
    ["GET", "/api/history?limit=50", "Past detections as JSON, newest first"],
], [1.7 * cm, 5.0 * cm, W - 6.7 * cm]))
S.append(Spacer(1, 3))
S.append(row(shot("ui_alert.png", 8.0 * cm, "Figure 2. UI with model selector and alert banner (screenshot from the earlier stub build).", max_h=5.4 * cm),
             shot("history.png", W - 8.4 * cm, "Figure 3. History page: model, result, confidence, alert flag.", max_h=5.4 * cm),
             widths=[8.4 * cm, W - 8.4 * cm]))

S.append(Paragraph("4. Containerization", h1))
S.append(Paragraph(
    "The <i>Dockerfile</i> uses python:3.11-slim, installs CPU-only PyTorch first (the default wheel pulls about 2 GB of "
    "CUDA libraries), then the API and model requirements, and swaps opencv-python for the headless build so no apt-get "
    "step is needed (an earlier apt-get step hung for 27 minutes on our network). It runs as a non-root user and starts uvicorn "
    "on port 8000. <i>docker-compose.yml</i> starts the full stack with <i>docker compose up --build</i>: the API with a "
    "volume for history, drift reports and downloaded models and a healthcheck on /health; Prometheus (9090), which scrapes "
    "api:8000/metrics; and Grafana (3000) with the datasource and the <i>FireWatch service and model health</i> dashboard "
    "provisioned from <i>monitoring/</i>. Secrets come from the environment; <i>.env.example</i> lists the variables.", body))
S.append(row(shot("containers.png", W / 2 - 0.3 * cm, "Figure 4. docker compose ps: API (healthy), Prometheus and Grafana running; /health from the API container.", max_h=4.6 * cm),
             shot("logs.png", W / 2 - 0.3 * cm, "Figure 5. Container logs: compose healthcheck calling /health every 30 s.", max_h=4.6 * cm),
             widths=[W / 2, W / 2]))

S.append(Paragraph("5. CI/CD", h1))
S.append(Paragraph(
    "<i>.github/workflows/ci.yml</i> runs on every push and on pull requests to main. <b>Job 1</b> (lint and test): "
    "ruff on <i>src/api</i>, <i>src/monitoring</i> and <i>tests</i>, then pytest (41 tests). <b>Job 2</b> (docker, after "
    "Job 1): builds the image, starts it and polls /health; on main it pushes <i>ghcr.io/ushnahkhan/firewatch</i> tagged "
    "latest and with the commit SHA using the built-in GITHUB_TOKEN. <b>Deployment:</b> Render watches main and rebuilds "
    "the Dockerfile on every merge (auto-deploy). Job 3 (Hugging Face push) is kept but skipped, because its "
    "<i>HF_TOKEN</i> secret is not set. <i>retrain.yml</i> runs on a drift dispatch. The run history "
    "shows the pipeline catching a real problem: runs #1 and #2 failed because a fresh install resolved opentelemetry-api "
    "1.46.0, which breaks FastAPI 0.165.1; pinning <i>opentelemetry-api&lt;1.46</i> fixed runs #3 to #6. A similar trap appeared "
    "in Phase 2: Evidently 0.7 does not import with pandas 3, so <i>pandas&lt;3</i> is pinned.", body))
S += shot("ci_runs.png", W * 0.75, "Figure 6. GitHub Actions run history: two failed runs, the dependency pin, then green runs including the push to main.")

S.append(Paragraph("6. Monitoring, drift and retraining", h1))
S.append(Paragraph(
    "<b>Service and model health.</b> <i>/metrics</i> exports request count by path and status (error rate is the 5xx share), "
    "request latency histogram, inference time, predictions per label, alerts, confidence distribution, loaded model version "
    "and the last drift result; Grafana charts these (request rate, p50/p95 latency, error rate, label mix, mean confidence, "
    "drift flag). <b>Drift.</b> <i>src/monitoring/drift.py</i> compares the newest 50 predictions with a reference window "
    "(the oldest 50, or a CSV of validation predictions) on top confidence, number of detections, latency and predicted label "
    "using Evidently's data-drift preset (K-S and chi-square tests); drift is declared when at least half the columns "
    "drift. It runs on a timer inside the API (<i>DRIFT_INTERVAL_SECONDS</i>) or on demand at <i>/drift</i>, and the HTML report is served at "
    "<i>/drift/report</i>. <b>Retraining hook.</b> On drift it writes <i>retrain_requested.json</i>, logs a WARNING and, when a "
    "token is configured, sends a <i>drift-detected</i> repository_dispatch that starts <i>retrain.yml</i> (opens an issue and lists the "
    "DVC stages). Training itself runs on a GPU through the Colab notebook, then <i>python -m src.tracking.register</i> "
    "registers the new version and a restart loads it. The figures below were produced by a local run with placeholder "
    "models and synthetic traffic: 35 requests to the detector, then 35 to the baseline (a model switch standing in "
    "for a real distribution shift), plus a few invalid uploads.", body))
half = W / 2
S.append(row(shot("prom_targets.png", half - 0.3 * cm, "Figure 7. Prometheus target health: firewatch-api /metrics is UP."),
             shot("prom_graph.png", half - 0.3 * cm, "Figure 8. Prometheus query: predictions by model and label."),
             widths=[half, half]))
S.append(row(shot("drift_report.png", half - 0.3 * cm, "Figure 9. Evidently report from /drift/report: drift in 2 of 4 columns.", max_h=4.6 * cm),
             shot("monitoring_log.png", half - 0.3 * cm, "Figure 10. Drift log, retrain request and /drift summary."),
             widths=[half, half]))

S.append(Paragraph("7. Cloud deployment (free tier)", h1))
S.append(Paragraph(
    "Deployed as a free Docker web service on Render (" + link(CFG["live_url"]) + "), built from the same Dockerfile and "
    "redeployed automatically on every merge to main. It serves the UI, /predict, /health, /metrics, /drift and /docs. "
    "We first planned a Hugging Face Docker Space, but Hugging Face now needs a PRO subscription for Docker Spaces. "
    "The free Render instance has 512 MB of RAM, too little to load PyTorch and the YOLO weights, so the live service "
    "runs without MLflow credentials and serves the placeholder models (/health reports model_source \"stub\"). "
    "With MLflow credentials and a larger instance the same image loads the registered models (checked against a local MLflow store). Free-tier limits: "
    "the service sleeps after 15 minutes without traffic (the first request then takes about a minute) and its disk "
    "resets on every restart, so history and drift reports start empty; Prometheus and Grafana run in the compose stack.", body))
S.append(row(shot("grafana.png", half - 0.3 * cm, "Figure 11. Grafana dashboard from the compose stack after test traffic (no 5xx errors, so the error-rate panel is empty).", box_h=1.3 * cm),
             shot("live_ui.png", half - 0.3 * cm, "Figure 12. Live UI at firewatch-lzdp.onrender.com: test image uploaded, fire box and alert banner (placeholder model).", box_h=1.3 * cm), widths=[half, half]))

S.append(Paragraph("8. Testing", h1))
S.append(Paragraph(
    "41 pytest tests run locally and in CI: API endpoints (valid and invalid uploads), labelling rule, alert thresholds and webhook, "
    "model selector, history storage, UI pages, and the Phase 2 additions: Prometheus counters and histograms, the model "
    "loader (stub default, fallback when weights are missing, fatal with FIREWATCH_REQUIRE_REAL), Evidently drift on shifted "
    "and stable data, the retraining flag file, the GitHub dispatch request (mocked) and the /drift endpoints. The MLflow "
    "registry path was also exercised against a local MLflow store with real MobileNetV3 and YOLO weight files.", body))
S += shot("pytest.png", W * 0.6, "Figure 13. pytest -v: 41 passed (full run).")

S.append(Paragraph("9. Team workflow and contributions", h1))
S.append(grid([
    ["Member", "Phase 1", "Phase 2"],
    ["Ushnah", "Repo, data ingestion and validation, splits, DVC remote",
     "Dockerfile, docker-compose, Docker build fixes, GitHub Actions CI and GHCR publishing, secrets handling"],
    ["Ayesha", "MobileNetV3 baseline",
     "FastAPI app, web UI, model selector, alerts, history page, first 31 tests, README and user guide"],
    ["Lamia", "YOLO detector, MLflow tracking and registry, comparison",
     "MLflow registry model loader, Prometheus metrics and Grafana, Evidently drift check, retraining hook and workflow, "
     "cloud deployment (Render), architecture diagram, report"],
], [1.7 * cm, 5.2 * cm, W - 6.9 * cm]))
S.append(Spacer(1, 3))
third = (W - 0.4 * cm) / 3
S.append(row(*[shot(n, third - 0.2 * cm, c, max_h=3.6 * cm) for n, c in [
    ("pr_docker_merged.png", "PR #2 (Docker) merged by a different member."),
    ("pr_api_stub_merged.png", "PR #3 (API) merged after review."),
    ("pr_tests_merged.png", "PR #4 (tests) merged after review."),
]], widths=[third] * 3))

S.append(Paragraph("10. Limitations", h1))
for t in [
    "Drift is measured on prediction statistics (confidence, count, label, latency) because ground-truth labels are not available in production; "
    "the default reference is the service's own first predictions, so a shifted start would hide drift. A validation-set CSV can be supplied instead.",
    "Retraining is triggered automatically but executed manually on a GPU; the free GitHub runner cannot train YOLO on D-Fire.",
    "Free hosting sleeps, forgets history and has too little memory for the real models, so the live service uses placeholder models. Image upload only (no video clips). Fog resembles smoke and night scenes are hard. Not a certified safety system.",
]:
    S.append(b(t))

doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm,
                      bottomMargin=1.5 * cm, title="FireWatch Phase 2 Report", author=CFG["team"])
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(1.6 * cm, 1.5 * cm, W, A4[1] - 2.7 * cm, id="f",
                                                         leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)],
                                   onPage=footer)])
doc.build(S)
print("wrote", OUT)
