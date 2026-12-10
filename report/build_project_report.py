"""Builds the full FireWatch project report (PDF).

Usage:  python report/build_project_report.py [output.pdf]
Reads report/report_config.json, the screenshots in report/shots/ and docs/screenshots/, the
metrics in reports/ and (if present) a few hard-negative test images from data/processed/hardneg.
Needs:  pip install reportlab pillow matplotlib   (Windows fonts Segoe UI and Consolas)
"""
import json
import os
import sys
import tempfile

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "report", "shots")
DOCSHOTS = os.path.join(ROOT, "docs", "screenshots")
REPORTS = os.path.join(ROOT, "reports")
EXTRA = os.path.join(ROOT, ".playwright-mcp")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "FireWatch_Project_Report.pdf")
CFG = json.load(open(os.path.join(ROOT, "report", "report_config.json"), encoding="utf-8"))
TMP = tempfile.mkdtemp()

FONTS = "C:/Windows/Fonts"
pdfmetrics.registerFont(TTFont("UI", f"{FONTS}/segoeui.ttf"))
pdfmetrics.registerFont(TTFont("UI-Bold", f"{FONTS}/segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("UI-Italic", f"{FONTS}/segoeuii.ttf"))
pdfmetrics.registerFont(TTFont("UI-BoldItalic", f"{FONTS}/segoeuiz.ttf"))
pdfmetrics.registerFont(TTFont("Mono", f"{FONTS}/consola.ttf"))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-Bold", italic="UI-Italic",
                              boldItalic="UI-BoldItalic")

INK = colors.HexColor("#1f2328")
MUTED = colors.HexColor("#5b6270")
ACCENT = colors.HexColor("#b4372a")
RULE = colors.HexColor("#d0d4da")
HEAD_BG = colors.HexColor("#eef0f3")
CODE_BG = colors.HexColor("#f5f6f8")

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm
W = PAGE_W - 2 * MARGIN

body = ParagraphStyle("body", fontName="UI", fontSize=9.6, leading=13.4, textColor=INK,
                      spaceAfter=5, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.4, leading=11.2, textColor=MUTED)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
h1 = ParagraphStyle("h1", fontName="UI-Bold", fontSize=15, leading=19, textColor=ACCENT,
                    spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="UI-Bold", fontSize=11.2, leading=15, textColor=INK,
                    spaceBefore=8, spaceAfter=3.5)
title = ParagraphStyle("title", fontName="UI-Bold", fontSize=26, leading=31, textColor=INK)
subtitle = ParagraphStyle("subtitle", fontName="UI", fontSize=12.5, leading=17, textColor=MUTED,
                          spaceAfter=10)
cap = ParagraphStyle("cap", fontName="UI-Italic", fontSize=8, leading=10.5, textColor=MUTED,
                     spaceBefore=3, spaceAfter=9)
cell = ParagraphStyle("cell", fontName="UI", fontSize=8.4, leading=11, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="UI-Bold")
code = ParagraphStyle("code", fontName="Mono", fontSize=7.9, leading=10.4, textColor=INK)


# ---------------------------------------------------------------- helpers
def P(text, style=body):
    return Paragraph(text, style)


def bullets(items, style=bullet):
    return [Paragraph(t, style, bulletText="\u2022") for t in items]


def table(rows, widths, header=True, bold_first_col=False, font_size=None):
    st = cell if font_size is None else ParagraphStyle("c", parent=cell, fontSize=font_size,
                                                       leading=font_size * 1.32)
    stb = ParagraphStyle("cb", parent=st, fontName="UI-Bold")
    data = []
    for r, row in enumerate(rows):
        out = []
        for c, v in enumerate(row):
            s = stb if (header and r == 0) or (bold_first_col and c == 0) else st
            out.append(v if not isinstance(v, str) else Paragraph(v, s))
        data.append(out)
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTED)]
    t.setStyle(TableStyle(style))
    return t


def img_path(*cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def figure(path, width, caption, max_h=None, crop=None, border=True):
    """Image scaled to width (optionally cropped: (left, top, right, bottom) fractions)."""
    if not path:
        return []
    im = PILImage.open(path).convert("RGB")
    if crop:
        x0, y0, x1, y1 = crop
        im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    if im.width > 2000:
        im = im.resize((2000, int(im.height * 2000 / im.width)), PILImage.LANCZOS)
    out = os.path.join(TMP, f"{len(os.listdir(TMP))}_{os.path.basename(path)}.png")
    im.save(out)
    h = width * im.height / im.width
    if max_h and h > max_h:
        width, h = width * max_h / h, max_h
    image = Image(out, width=width, height=h)
    if border:
        frame = Table([[image]], colWidths=[width + 2])
        frame.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, RULE),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                   ("TOPPADDING", (0, 0), (-1, -1), 0),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        image = frame
    return [KeepTogether([image, Paragraph(caption, cap)])]


def side_by_side(items, caption):
    """items: list of (path, crop) shown in one row, same height."""
    ims = []
    for path, crop in items:
        im = PILImage.open(path).convert("RGB")
        if crop:
            x0, y0, x1, y1 = crop
            im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
        ims.append(im)
    gap = 0.3 * cm
    ratios = [im.width / im.height for im in ims]
    h = (W - gap * (len(ims) - 1)) / sum(ratios)
    cells = []
    for i, im in enumerate(ims):
        out = os.path.join(TMP, f"sbs_{len(os.listdir(TMP))}.png")
        im.save(out)
        cells.append(Image(out, width=h * ratios[i], height=h))
    t = Table([cells], colWidths=[h * r + (gap if i < len(ims) - 1 else 0) for i, r in enumerate(ratios)])
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                           ("ALIGN", (0, 0), (-1, -1), "LEFT")]))
    return [KeepTogether([t, Paragraph(caption, cap)])]


def codeblock(text):
    t = Table([[Preformatted(text.strip("\n"), code)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                           ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return [t, Spacer(1, 7)]


# ---------------------------------------------------------------- architecture diagram
def architecture():
    dw, dh = W, 9.4 * cm
    d = Drawing(dw, dh)
    bw, bh = 3.62 * cm, 2.0 * cm
    xs = [0.62 * cm + i * (bw + 0.78 * cm) for i in range(4)]
    ys = [7.1 * cm, 3.95 * cm, 0.55 * cm]
    tints = {
        "data": ("#fdf1e7", "#d9935f"), "ship": ("#eaf2fc", "#7fa9de"),
        "serve": ("#e7f5ec", "#6fb487"), "mon": ("#f1f2f4", "#9aa1ab"),
    }

    def box(c, r, head, lines, kind):
        fill, stroke = tints[kind]
        x, y = xs[c], ys[r]
        d.add(Rect(x, y, bw, bh, rx=6, ry=6, fillColor=colors.HexColor(fill),
                   strokeColor=colors.HexColor(stroke), strokeWidth=0.9))
        d.add(String(x + bw / 2, y + bh - 0.5 * cm, head, fontName="UI-Bold", fontSize=7.6,
                     fillColor=INK, textAnchor="middle"))
        for i, ln in enumerate(lines):
            d.add(String(x + bw / 2, y + bh - 0.95 * cm - i * 0.34 * cm, ln, fontName="UI",
                         fontSize=6.5, fillColor=MUTED, textAnchor="middle"))

    def head(x, y, direction):
        s = 4.2
        if direction == "r":
            pts = [x, y, x - s * 1.6, y + s, x - s * 1.6, y - s]
        elif direction == "l":
            pts = [x, y, x + s * 1.6, y + s, x + s * 1.6, y - s]
        elif direction == "u":
            pts = [x, y, x - s, y - s * 1.6, x + s, y - s * 1.6]
        else:
            pts = [x, y, x - s, y + s * 1.6, x + s, y + s * 1.6]
        d.add(Polygon(pts, fillColor=INK, strokeColor=INK, strokeWidth=0.1))

    def line(points, dashed=False, end=None):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            ln = Line(x1, y1, x2, y2, strokeColor=INK, strokeWidth=0.9)
            if dashed:
                ln.strokeDashArray = [3, 2.5]
            d.add(ln)
        if end:
            head(*points[-1], end)

    def label(x, y, text, anchor="middle"):
        d.add(String(x, y, text, fontName="UI-Italic", fontSize=6.3, fillColor=MUTED, textAnchor=anchor))

    # row 1: data and training
    box(0, 0, "Data sources", ["Kaggle: D-Fire, Simuletic", "torchvision: Flowers102,", "Places365 (hard negatives)"], "data")
    box(1, 0, "DVC pipeline", ["11 stages in dvc.yaml", "ingest, validate, prepare", "remote: DagsHub storage"], "data")
    box(2, 0, "Training on Colab (T4 GPU)", ["MobileNetV3-small baseline", "YOLOv8-nano detector", "dvc repro + notebooks"], "data")
    box(3, 0, "MLflow on DagsHub", ["runs, metrics, artifacts", "registry, alias staging", "ONNX export per version"], "data")
    # row 2: delivery and serving
    box(0, 1, "GHCR image", ["ghcr.io/ushnahkhan/firewatch", "tags: latest + commit SHA"], "ship")
    box(1, 1, "GitHub Actions CI", ["ruff lint, pytest (62 tests)", "docker build", "/health smoke test"], "ship")
    box(2, 1, "GitHub repository", ["feature branches", "pull requests reviewed", "by another member"], "ship")
    box(3, 1, "Render (free, 512 MB)", ["Docker: FastAPI + onnxruntime", "web UI, /predict, /metrics", "SQLite history, alerts"], "serve")
    # row 3: monitoring and users
    box(0, 2, "retrain.yml", ["opens a GitHub issue", "lists the DVC stages", "to re-run"], "mon")
    box(1, 2, "Evidently drift check", ["newest vs reference window", "hook: flag file +", "repository_dispatch"], "mon")
    box(2, 2, "Prometheus + Grafana", ["latency, errors, labels,", "confidence, model version", "(docker compose stack)"], "mon")
    box(3, 2, "Users", ["browser or API client", "upload an image,", "get label + boxes"], "serve")

    mid = lambda c: xs[c] + bw / 2  # noqa: E731
    r1y, r2y, r3y = ys[0] + bh / 2, ys[1] + bh / 2, ys[2] + bh / 2
    # row-1 flow
    for c in range(3):
        line([(xs[c] + bw, r1y), (xs[c + 1], r1y)], end="r")
    # row-2 flow: repo -> CI -> GHCR, repo -> Render
    line([(xs[2], r2y), (xs[1] + bw, r2y)], end="l")
    line([(xs[1], r2y), (xs[0] + bw, r2y)], end="l")
    line([(xs[2] + bw, r2y), (xs[3], r2y)], end="r")
    # MLflow -> Render
    line([(mid(3), ys[0]), (mid(3), ys[1] + bh)], end="d")
    label(mid(3) - 0.15 * cm, (ys[0] + ys[1] + bh) / 2 - 0.08 * cm, "ONNX models at startup", anchor="end")
    # Render -> monitoring bus
    gy = (ys[1] + ys[2] + bh) / 2
    bx = xs[3] + 0.8 * cm
    line([(bx, ys[1]), (bx, gy), (mid(1), gy)])
    line([(mid(2), gy), (mid(2), ys[2] + bh)], end="d")
    line([(mid(1), gy), (mid(1), ys[2] + bh)], end="d")
    label((mid(2) + bx) / 2, gy + 0.12 * cm, "/metrics scrape")
    label((mid(1) + mid(2)) / 2, gy + 0.12 * cm, "prediction history")
    # users <-> Render
    ux = xs[3] + bw - 0.8 * cm
    line([(ux, ys[2] + bh), (ux, ys[1])], end="u")
    label(ux + 0.12 * cm, gy - 0.3 * cm, "HTTPS", anchor="start")
    # drift -> retrain.yml
    line([(xs[1], r3y), (xs[0] + bw, r3y)], end="l")
    # feedback: retrain -> training (dashed)
    fy = (ys[1] + bh + ys[0]) / 2
    fx = 0.22 * cm
    line([(xs[0], r3y), (fx, r3y), (fx, fy), (mid(2), fy), (mid(2), ys[0])], dashed=True, end="u")
    label(mid(0) + 0.2 * cm, fy + 0.12 * cm, "manual step: retrain on GPU, register a new version")
    return d


# ---------------------------------------------------------------- charts and montages
def v1_v2_chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(f"{FONTS}/segoeui.ttf")
    plt.rcParams["font.family"] = "Segoe UI"
    m = json.load(open(os.path.join(REPORTS, "baseline_metrics.json"), encoding="utf-8"))
    v1 = {"D-Fire macro-F1": 0.772, "D-Fire normal recall": 0.662, "D-Fire smoke recall": 0.789,
          "D-Fire fire recall": 0.942, "Simuletic macro-F1": 0.824, "Simuletic fire recall": 0.833}
    df, sim = m["dfire_test"], m["simuletic_test"]
    v2 = {"D-Fire macro-F1": df["f1"], "D-Fire normal recall": df["per_class"]["normal"]["recall"],
          "D-Fire smoke recall": df["per_class"]["smoke"]["recall"],
          "D-Fire fire recall": df["per_class"]["fire"]["recall"],
          "Simuletic macro-F1": sim["f1"], "Simuletic fire recall": sim["per_class"]["fire"]["recall"]}
    names = list(v1)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=220)
    hgt = 0.36
    ys = range(len(names))
    b1 = ax.barh([y + hgt / 2 + 0.01 for y in ys], [v1[n] for n in names], hgt, color="#257de0",
                 label="v1 (10% of D-Fire, 2 epochs)", edgecolor="white", linewidth=1)
    b2 = ax.barh([y - hgt / 2 - 0.01 for y in ys], [v2[n] for n in names], hgt, color="#f47230",
                 label="v2 (full D-Fire + hard negatives, 10 epochs)", edgecolor="white", linewidth=1)
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=7.5, color="#1f2328")
    ax.set_yticks(list(ys), names, fontsize=8.5, color="#1f2328")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("score (higher is better)", fontsize=8, color="#5b6270")
    ax.tick_params(axis="x", labelsize=7.5, colors="#5b6270")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e8eb", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c7ccd3")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    out = os.path.join(TMP, "v1_v2.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def hardneg_strip():
    base = os.path.join(ROOT, "data", "processed", "hardneg", "test")
    picks = ["flowers_class077_0001.jpg", "flowers_class050_0001.jpg", "places_sky_0001.jpg",
             "places_shopfront_0001.jpg", "places_bazaar-outdoor_0001.jpg", "places_candy_store_0001.jpg",
             "places_movie_theater-indoor_0001.jpg", "places_canyon_0001.jpg"]
    files = [os.path.join(base, p) for p in picks if os.path.exists(os.path.join(base, p))]
    if len(files) < 4:
        return None
    th = 200
    tiles = []
    for f in files:
        im = PILImage.open(f).convert("RGB")
        side = min(im.size)
        im = im.crop(((im.width - side) // 2, (im.height - side) // 2,
                      (im.width + side) // 2, (im.height + side) // 2)).resize((th, th))
        tiles.append(im)
    gap = 6
    strip = PILImage.new("RGB", (len(tiles) * th + (len(tiles) - 1) * gap, th), "white")
    for i, t in enumerate(tiles):
        strip.paste(t, (i * (th + gap), 0))
    out = os.path.join(TMP, "hardneg_strip.png")
    strip.save(out)
    return out


# ---------------------------------------------------------------- page decoration
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("UI", 7.8)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(MARGIN, PAGE_H - 1.15 * cm, "FireWatch: project report")
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.15 * cm, "Fire and smoke detection, end-to-end MLOps")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, PAGE_H - 1.3 * cm, PAGE_W - MARGIN, PAGE_H - 1.3 * cm)
    canvas.drawCentredString(PAGE_W / 2, 1.0 * cm, str(doc.page))
    canvas.restoreState()


# ---------------------------------------------------------------- content
def build():
    m = json.load(open(os.path.join(REPORTS, "baseline_metrics.json"), encoding="utf-8"))
    hn = json.load(open(os.path.join(REPORTS, "hardneg_stats.json"), encoding="utf-8"))
    df, sim, hard = m["dfire_test"], m["simuletic_test"], m["hardneg_test"]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731

    s = []
    # ---------------- title block
    s += [Spacer(1, 0.4 * cm), P("FireWatch", title),
          P("Fire and smoke detection in camera images, built as an end-to-end MLOps project", subtitle)]
    s.append(table([
        ["Team", CFG["team"]],
        ["Roll numbers", CFG["roll_numbers"]],
        ["Code", f'<link href="{CFG["github_url"]}" color="#1757ac">{CFG["github_url"]}</link>'],
        ["Data and experiments", f'<link href="{CFG["dagshub_url"]}" color="#1757ac">{CFG["dagshub_url"]}</link> (DVC storage, MLflow)'],
        ["Live application", f'<link href="{CFG["live_url"]}" color="#1757ac">{CFG["live_url"]}</link>'],
        ["Report date", "December 2026"],
    ], [0.24, 0.76], header=False, bold_first_col=True))
    s.append(Spacer(1, 0.45 * cm))

    s.append(P("Summary", h1))
    s.append(P(
        "FireWatch looks at a camera image and says whether it shows <b>fire</b>, <b>smoke</b> or neither "
        "(<b>normal</b>). For fire and smoke it can also draw boxes around them, and a confident detection "
        "raises an alert. It is a course project and a prototype, not a certified safety system. The focus is the "
        "engineering around the models: versioned data, tracked experiments, a model registry, an API, containers, "
        "automated tests and deployment, monitoring and a retraining loop."))
    s.append(P(
        "Two models were built and compared. The <b>baseline</b> is a small image classifier (MobileNetV3-small) "
        "that gives one label per image. The <b>main model</b> is an object detector (YOLOv8-nano) that finds and "
        "boxes each fire or smoke region. Both are trained on the public D-Fire dataset and tested on its held-out "
        "test split and on a second, smaller CCTV dataset (Simuletic)."))
    s += bullets([
        "<b>Detector:</b> image-level F1 <b>0.91</b> on the D-Fire test set (4,306 images), box mAP@0.5 0.73.",
        f"<b>Baseline v2:</b> F1 <b>{df['f1']:.2f}</b> on D-Fire test, up from 0.77 for v1. On 756 held-out "
        f"flowers, sunsets, neon streets and orange objects it raises a false alarm on only "
        f"<b>{pct(hard['alarms_serving']['false_alarm_rate'])}</b> of images.",
        "<b>Live service:</b> both models run as ONNX on a free 512 MB Render instance, are pulled from the MLflow "
        "model registry at startup and answer in a few milliseconds (baseline) to under a second (detector).",
        "<b>Pipeline:</b> 11 DVC stages rebuild everything from the raw data with <font name='Mono'>dvc repro</font>; "
        "62 automated tests and a Docker smoke test run on every push.",
    ])
    s.append(P(
        "Section 11 lists the problems we ran into and how each was solved. The largest was a deployment that "
        "silently served placeholder models, so every image got the same answer. Then real models raised false "
        "alarms on colourful everyday photos, which we fixed by retraining the baseline with \u201chard negative\u201d images."))

    # ---------------- 1 problem
    s.append(P("1. Problem and goals", h1))
    s.append(P(
        "Fires are often first visible on camera as a small flame or a thin column of smoke. A system that "
        "watches camera feeds and flags these early can shorten response times. Doing this reliably is hard for "
        "three reasons: smoke is faint and looks like fog, cloud or steam; fire shares its colours with sunsets, "
        "lamps, neon signs and many objects; and a system that raises too many false alarms is quickly ignored."))
    s.append(P("The project goals were:"))
    s += bullets([
        "train and compare a simple baseline and a stronger main model, with metrics that are fair to both;",
        "make the whole pipeline reproducible: data, preprocessing, training and evaluation are re-run from one command;",
        "track every experiment and register the chosen models so that the service always loads a known version;",
        "serve the models through an API and a web page, packaged in Docker, tested and deployed automatically;",
        "monitor the running service and detect when its inputs or outputs drift, with a hook that requests retraining.",
    ])

    # ---------------- 2 architecture
    s.append(CondPageBreak(12 * cm))
    s.append(P("2. System architecture", h1))
    s.append(P(
        "The system has four parts: the <b>data and training plane</b> (top row), <b>delivery</b> through GitHub "
        "(middle row), the <b>running service</b> on Render, and <b>monitoring</b> with a retraining loop (bottom row)."))
    s.append(KeepTogether([architecture(), P(
        "Figure 1. FireWatch architecture. Solid arrows are automatic; the dashed arrow is the manual step of "
        "retraining on a GPU and registering a new model version.", cap)]))
    s += bullets([
        "<b>Data to model.</b> DVC downloads the datasets, checks them, prepares the training files and stores "
        "every version on DagsHub. Training runs on a Google Colab GPU. Every run is logged to MLflow, and the "
        "chosen version of each model is registered under the alias <font name='Mono'>staging</font> together "
        "with an ONNX export.",
        "<b>Code to service.</b> Every push to GitHub runs the CI workflow (lint, tests, Docker build, smoke test). "
        "On <font name='Mono'>main</font> it also publishes the image to the GitHub Container Registry. Render "
        "rebuilds the same Dockerfile when its branch changes. At startup the container downloads the ONNX models "
        "that carry the <font name='Mono'>staging</font> alias.",
        "<b>Service to monitoring.</b> The API exposes Prometheus metrics, keeps a history of predictions and runs "
        "an Evidently drift check over it. When drift is found it writes a retrain request and starts a GitHub "
        "workflow that opens an issue listing the DVC stages to re-run.",
    ])

    # ---------------- 3 datasets
    s.append(P("3. Datasets", h1))
    s.append(table([
        ["Dataset", "Source", "Size and labels", "Used for"],
        ["D-Fire", "Kaggle (D-Fire smoke and fire detection, YOLO format)",
         "21,527 images with YOLO boxes for smoke and fire, split 14,122 train / 3,099 val / 4,306 test",
         "training both models; main test set"],
        ["Simuletic CCTV", "Kaggle (Simuletic CCTV smoke and fire emergency detection dataset)",
         "239 usable images from 48 scene variants; test split 50 images (30 fire, 20 smoke, no normal)",
         "second-domain test; a small share of detector train/val"],
        ["Hard negatives", "Oxford Flowers102 and MIT Places365 (val, 256 px) via torchvision",
         f"{sum(v['images'] if isinstance(v, dict) and 'images' in v else 0 for v in hn.values()) or 5040:,} normal images: 20 per flower class (102 classes) and 100 "
         "per scene for 30 Places365 scenes; 3,528 / 756 / 756",
         "baseline v2 only: teaches the model that warm colours alone are not fire"],
        ["FIRESENSE", "Zenodo", "videos with only per-video positive/negative labels", "not used: no boxes"],
    ], [0.15, 0.26, 0.36, 0.23]))
    s.append(Spacer(1, 6))
    s.append(P(
        "<b>Labels.</b> The class map lives in one file, <font name='Mono'>configs/classes.yaml</font> "
        "(0 = smoke, 1 = fire, D-Fire's own order). Simuletic labels are remapped by class <i>name</i>, so a "
        "different source order cannot silently swap classes. The baseline needs one label per image. It is derived "
        "from the boxes with a fixed rule: <i>fire</i> if the image has any fire box, else <i>smoke</i> if it "
        "has any smoke box, else <i>normal</i>. The detector's boxes are turned into an image label the same way, "
        "so the two models are scored on identical labels. On the D-Fire test set this gives 1,115 fire, "
        "1,186 smoke and 2,005 normal images."))
    s.append(P(
        "<b>Hard negatives.</b> D-Fire's normal images are mostly plain outdoor and CCTV scenes, so a classifier "
        "can learn that \u201cwarm colours mean fire\u201d. We added images that are colourful but safe: flowers (including "
        "lotus, sunflower and tiger lily), sunsets and sky, neon streets and markets, and places full of orange or red "
        "objects (car showrooms, gas stations, candy stores). Scene types that can genuinely contain fire, smoke or "
        "steam (volcano, campsite, kitchens, sauna, hot spring, industrial area and others) are refused in code. "
        "Each category is split 70/15/15 with a fixed seed."))
    strip = hardneg_strip()
    if strip:
        s += figure(strip, W, "Figure 2. Examples from the hard-negative test split (never seen in training): lotus, "
                    "flowers, sky, shopfront, bazaar, candy store, cinema, canyon. All are labelled normal.",
                    border=False)

    # ---------------- 4 data pipeline
    s.append(P("4. Data pipeline, validation and versioning", h1))
    s.append(P(
        "The pipeline is defined in <font name='Mono'>dvc.yaml</font> as named stages, and their settings are in "
        "<font name='Mono'>params.yaml</font>. DVC records the exact hash of every input and output in "
        "<font name='Mono'>dvc.lock</font>, which is committed to Git. A stage re-runs only when its code, data or "
        "settings change. The data and model files are stored on DagsHub, so Git holds only small text files."))
    s.append(table([
        ["Stage", "What it does"],
        ["ingest", "downloads D-Fire and Simuletic from Kaggle, only if they are missing"],
        ["validate, validate_simuletic", "check the raw data and stop the pipeline on errors (see below); write a JSON report"],
        ["prepare", "cleans D-Fire boxes, writes the YOLO dataset and the image-level labels (baseline_labels.csv)"],
        ["prepare_simuletic", "remaps classes by name, splits by scene variant, merges its train/val into the detector data"],
        ["prepare_hardneg", "downloads Flowers102 and Places365, samples the configured categories, writes the normal images"],
        ["train_baseline, evaluate_baseline", "train MobileNetV3-small; evaluate on D-Fire, Simuletic and hard-negative test sets"],
        ["train_detector, evaluate_detector", "fine-tune YOLOv8-nano; box and image-level metrics on both test sets"],
        ["compare", "baseline vs detector table and chart on every shared test set"],
    ], [0.3, 0.7], bold_first_col=True))
    s.append(Spacer(1, 6))
    s.append(P("<b>Validation checks</b> run before any training and fail the pipeline on:"))
    s += bullets([
        "missing or orphan label files, unreadable images, label lines without 5 fields, invalid class ids;",
        "boxes outside the 0 to 1 range or with zero or negative size, and a class order that differs from "
        "<font name='Mono'>configs/classes.yaml</font>;",
        "the same filename in two splits and, for Simuletic, the same scene variant in two splits (otherwise "
        "near-identical frames would leak from training into the test set).",
    ])
    s.append(P(
        "Small, known problems are fixed instead of failing: <font name='Mono'>prepare</font> drops 18 zero-size "
        "D-Fire boxes and clips 379 boxes that overhang the image edge. One Simuletic image without a label file is "
        "excluded through <font name='Mono'>params.yaml</font> and listed in the validation report."))

    # ---------------- 5 models
    s.append(P("5. Models and training", h1))
    s.append(P("5.1 Baseline: MobileNetV3-small classifier", h2))
    s.append(P(
        "A compact convolutional network pre-trained on ImageNet, with its last layer replaced by a 3-way output "
        "(fire, smoke, normal). It sees the whole image at 224 \u00d7 224 pixels and outputs one label with a "
        "probability. It is cheap to run but cannot say <i>where</i> the fire is."))
    s.append(table([
        ["Setting", "v1 (first version)", "v2 (current, served)"],
        ["Training data", "10% of D-Fire train", "all of D-Fire train + 3,528 hard-negative images"],
        ["Epochs / hardware", "2 epochs on a laptop CPU", "10 epochs on a Colab T4 GPU"],
        ["Optimiser", "AdamW, lr 0.001, weight decay 1e-4, cosine schedule", "same"],
        ["Augmentation", "horizontal flip, colour jitter 0.2",
         "flip, colour jitter 0.2 (brightness/contrast/saturation only: a hue shift would recolour fire), "
         "random resized crop (scale 0.6 to 1)"],
        ["Model selection", "best epoch by validation macro-F1", "same"],
    ], [0.2, 0.33, 0.47], bold_first_col=True))
    s.append(P("5.2 Main model: YOLOv8-nano detector", h2))
    s.append(P(
        "A one-stage object detector (Ultralytics YOLOv8, nano size, about 3 million parameters) pre-trained on "
        "COCO and fine-tuned to find two classes, smoke and fire. It looks at the image at 640 \u00d7 640 pixels and "
        "returns boxes with a class and confidence. Two configurations were trained for 15 epochs on a Colab T4 GPU "
        "with SGD and batch size 32: learning rate 0.01 (<font name='Mono'>detector-v1</font>) and 0.002 "
        "(<font name='Mono'>detector-lr2e-3</font>). The second had the better validation mAP@0.5:0.95 "
        "(0.423 vs 0.405) and is the registered model."))
    s.append(P("5.3 Evaluation method", h2))
    s += bullets([
        "<b>Image-level precision, recall and F1</b> for both models, using the same fire/smoke/normal labels and "
        "the macro average over the classes present in the test set. This is the fair comparison.",
        "<b>Box-level metrics</b> for the detector only: precision, recall, mAP@0.5 and mAP@0.5:0.95.",
        "<b>False-alarm rate</b>: the share of truly normal images labelled fire or smoke. It is reported at the "
        "plain arg-max decision and at the threshold the live API uses (0.60 for the baseline).",
        "<b>Inference time</b> per image with batch size 1. The machines differ between runs, so treat the times "
        "as rough.",
    ])

    # ---------------- 6 results
    s.append(P("6. Results", h1))
    s.append(table([
        ["Model", "Test set", "Precision", "Recall", "F1", "mAP@0.5"],
        ["Detector (YOLOv8-nano, registered)", "D-Fire (4,306)", "0.922", "0.902", "<b>0.911</b>", "0.733"],
        ["Detector (YOLOv8-nano, registered)", "Simuletic (50)", "1.000", "0.967", "0.983", "0.846"],
        ["Baseline v2 (MobileNetV3-small)", "D-Fire (4,306)", f"{df['precision']:.3f}", f"{df['recall']:.3f}",
         f"<b>{df['f1']:.3f}</b>", "n/a"],
        ["Baseline v2 (MobileNetV3-small)", "Simuletic (50)", f"{sim['precision']:.3f}", f"{sim['recall']:.3f}",
         f"{sim['f1']:.3f}", "n/a"],
        ["Baseline v1", "D-Fire (4,306)", "0.775", "0.798", "0.772", "n/a"],
        ["Baseline v1", "Simuletic (50)", "0.831", "0.817", "0.824", "n/a"],
    ], [0.33, 0.17, 0.125, 0.125, 0.125, 0.125]))
    s.append(P("Image-level metrics, macro average. Simuletic has no normal images, so its macro covers fire and "
               "smoke only.", cap))
    s.append(P(
        "The detector is the stronger model across the board on Simuletic. On D-Fire, the retrained baseline v2 now "
        "matches or beats it at the whole-image label (F1 0.95 vs 0.91), while the detector adds the box locations. "
        "Its weakest class is smoke: 199 of 1,186 D-Fire smoke images get no confident smoke box."))
    s.append(P("6.1 Baseline v1 vs v2", h2))
    s.append(P(
        "Both versions are scored on exactly the same test images. The main change is in false alarms: v1 labelled "
        "a third of D-Fire's normal images as fire or smoke; v2 labels 2 to 3% of them, and under 1% of the "
        "colourful hard-negative images, at the threshold the live service uses."))
    s.append(table([
        ["False alarms (normal images labelled fire/smoke)", "at arg-max", "at the API threshold 0.60"],
        ["D-Fire test, 2,005 normal images", pct(df["alarms_argmax"]["false_alarm_rate"]),
         pct(df["alarms_serving"]["false_alarm_rate"])],
        ["Hard-negative test, 756 flowers and scenes", pct(hard["alarms_argmax"]["false_alarm_rate"]),
         pct(hard["alarms_serving"]["false_alarm_rate"])],
        ["For comparison, v1 on D-Fire test", "33.8%", "n/a"],
    ], [0.5, 0.2, 0.3]))
    s.append(Spacer(1, 8))
    s += figure(v1_v2_chart(), W * 0.92, "Figure 3. Baseline v1 vs v2 on the same test images. v2 mainly fixes "
                "false alarms (normal recall 0.66 to 0.97) and smoke recall, but loses fire recall on the small "
                "Simuletic set.", border=False)
    s += side_by_side([(os.path.join(REPORTS, "baseline_cm_dfire_test_baseline.png"), (0.05, 0.03, 0.93, 0.98)),
                       (os.path.join(REPORTS, "baseline_cm_hardneg_test_baseline.png"), (0.05, 0.03, 0.93, 0.98)),
                       (os.path.join(REPORTS, "baseline_cm_simuletic_test_baseline.png"), (0.05, 0.03, 0.93, 0.98))],
                      "Figure 4. Baseline v2 confusion matrices (rows = true class, columns = predicted): D-Fire "
                      "test, hard-negative test and Simuletic test. On Simuletic, 14 of 30 fire images are "
                      "predicted normal.")

    # ---------------- 7 tracking
    s.append(P("7. Experiment tracking and model registry", h1))
    s.append(P(
        "Every training and evaluation run logs to an MLflow server hosted by DagsHub. A run records its settings, "
        "per-epoch losses and validation scores, final test metrics, confusion matrices and plots, and the weights. "
        "The tracking helpers do nothing when no MLflow address is set, so the code also runs offline. "
        "Ultralytics' built-in MLflow logging is switched off so that both models log in the same way."))
    s += bullets([
        "<font name='Mono'>firewatch-detector</font> version 1 is run <font name='Mono'>detector-lr2e-3</font>, "
        "chosen by validation mAP@0.5:0.95.",
        "<font name='Mono'>firewatch-baseline</font> version 2 is run <font name='Mono'>baseline-v2-hardneg</font>.",
        "Each served version carries the alias <font name='Mono'>staging</font> and an <font name='Mono'>onnx/</font> "
        "folder (model.onnx + meta.json). <font name='Mono'>src.tracking.export_onnx</font> creates that folder "
        "and checks that onnxruntime and PyTorch give the same outputs before uploading. The API resolves "
        "\u201calias staging, else newest version\u201d, so promoting a model needs only an alias change and a restart.",
    ])
    s += figure(img_path(os.path.join(DOCSHOTS, "mlflow_registry_staging.png")), W,
                "Figure 5. MLflow model registry on DagsHub: the detector version with the staging alias.")

    # ---------------- 8 serving
    s.append(P("8. Serving: API and web application", h1))
    s.append(P(
        "The service is a FastAPI application (<font name='Mono'>src/api</font>) with a small web page. A user "
        "uploads an image, picks the detector or the baseline, and gets back the label, any boxes with their "
        "confidence, the inference time and the model version. Every prediction is stored in SQLite and shown on a "
        "history page. A fire or smoke result at or above the alert threshold (0.5) logs a warning and can call a "
        "webhook."))
    s.append(table([
        ["Method", "Path", "Purpose"],
        ["GET", "/  and  /history", "upload page with model selector and alert banner; history page"],
        ["POST", "/predict?model=detector|baseline", "multipart image upload; returns label, boxes, confidence, latency, version"],
        ["GET", "/health, /models", "status, loaded model version and its source (mlflow, local or stub); model list"],
        ["GET", "/metrics", "Prometheus metrics"],
        ["GET", "/drift, /drift/report", "run the drift check (optionally trigger retraining); latest Evidently report"],
        ["GET", "/api/history", "past predictions as JSON"],
    ], [0.1, 0.33, 0.57]))
    s.append(Spacer(1, 6))
    s.append(P(
        "<b>How the models run.</b> The service does not use PyTorch at all. Both models are exported to ONNX "
        "(about 12 MB for the detector, 6 MB for the baseline) and run with onnxruntime. The pre- and post-processing "
        "is reimplemented in NumPy and tested against the original: letterbox resize to 640 with grey padding, "
        "decoding of YOLO's output, per-class non-maximum suppression at IoU 0.45, and the classifier's resize, "
        "ImageNet normalisation and softmax. The whole service needs about 175 MB of memory."))
    s.append(P(
        "<b>Decision thresholds.</b> A detector box below 0.40 confidence and a baseline fire/smoke probability below "
        "0.60 count as normal. Both are configurable through environment variables. With "
        "<font name='Mono'>FIREWATCH_REQUIRE_REAL=1</font>, set in the Docker image, the service refuses to start if "
        "it cannot load the real models instead of falling back to placeholders."))
    live = img_path(os.path.join(EXTRA, "live_lotus.png"), os.path.join(SHOTS, "live_ui.png"))
    s += figure(live, W * 0.8, "Figure 6. The live service on Render: a lotus from the held-out test set is "
                "labelled normal by baseline v2 in 4.5 ms (the detector also returns normal). Before the fixes in "
                "section 11 this image was reported as fire.", crop=(0.08, 0.02, 0.92, 0.8))

    # ---------------- 9 containers + CI
    s.append(P("9. Containers and CI/CD", h1))
    s.append(P(
        "The <b>Dockerfile</b> builds a small image from <font name='Mono'>python:3.11-slim</font> with only the "
        "serving dependencies (FastAPI, onnxruntime, NumPy, mlflow-skinny, Prometheus client, Evidently). It runs "
        "as a non-root user and starts Uvicorn on port 8000. <b>docker-compose.yml</b> starts the whole stack with "
        "one command: the API (with a volume for history and a health check), Prometheus scraping "
        "<font name='Mono'>/metrics</font>, and Grafana with a pre-built dashboard. Secrets come only from "
        "environment variables; <font name='Mono'>.env.example</font> lists them."))
    s.append(P("The GitHub Actions workflow <font name='Mono'>ci.yml</font> runs on every push and pull request:"))
    s += bullets([
        "<b>Lint and test:</b> ruff, then the pytest suite (62 tests).",
        "<b>Docker:</b> build the image, start it and poll <font name='Mono'>/health</font> as a smoke test "
        "(with placeholder models, since CI has no registry credentials).",
        "<b>Publish:</b> on <font name='Mono'>main</font>, push <font name='Mono'>ghcr.io/ushnahkhan/firewatch</font> "
        "tagged <font name='Mono'>latest</font> and with the commit SHA.",
        "<b>Deploy:</b> Render watches the branch and rebuilds the same Dockerfile on each change.",
    ])
    s += figure(img_path(os.path.join(SHOTS, "ci_runs.png")), W * 0.85,
                "Figure 7. CI run history: the first two runs failed on a broken dependency (see section 11), the "
                "pin fixed it and later runs are green.")

    # ---------------- 10 monitoring
    s.append(P("10. Monitoring, drift detection and retraining", h1))
    s += bullets([
        "<b>Service health.</b> The API exports request counts by path and status (error rate is the 5xx share), "
        "a latency histogram, inference time, predictions per label, alerts, confidence and the loaded model "
        "version. Prometheus scrapes these and Grafana charts them.",
        "<b>Drift.</b> In production there are no ground-truth labels, so drift is measured on what the model "
        "outputs. Evidently compares the newest 50 predictions with a reference window on top confidence, "
        "number of detections, latency and predicted label (K-S and chi-square tests). Drift is declared when at least "
        "half of these columns drift. The check runs on a timer inside the API or on demand at "
        "<font name='Mono'>/drift</font>.",
        "<b>Retraining hook.</b> On drift the service writes <font name='Mono'>retrain_requested.json</font>, logs a "
        "warning and, if a GitHub token is configured, sends a <font name='Mono'>repository_dispatch</font> that "
        "starts <font name='Mono'>retrain.yml</font>. That workflow opens an issue with the drift details. Training "
        "itself is run by a person on a Colab GPU with the provided notebooks, because the free CI runners cannot "
        "train on D-Fire.",
    ])
    s += figure(img_path(os.path.join(SHOTS, "grafana.png")), W,
                "Figure 8. Grafana dashboard from the compose stack after test traffic: request rate, latency, "
                "errors, predictions per label, alerts and inference time.", crop=(0, 0, 1, 0.97), max_h=6.1 * cm)
    s += figure(img_path(os.path.join(SHOTS, "drift_report.png")), W * 0.9,
                "Figure 9. Evidently drift report served at /drift/report: drift in 2 of 4 columns after a "
                "simulated shift.", max_h=5.6 * cm, crop=(0, 0, 1, 0.595))

    # ---------------- 11 hurdles
    s.append(CondPageBreak(9 * cm))
    s.append(P("11. Hurdles and how we solved them", h1))
    s.append(P(
        "The list below is in the order the problems appeared. Several were found only because a check or test was "
        "in place: the validation stage, the CI build, the health endpoint, and the per-set false-alarm metric."))
    hurdles = [
        ["Problem", "Cause", "Fix"],
        ["FIRESENSE could not be used as planned",
         "Its record only has per-video positive/negative labels, no boxes, so a detector cannot be scored on it",
         "Dropped it; used the Simuletic CCTV set as the second, different-domain test set"],
        ["Dirty labels in D-Fire and Simuletic",
         "18 zero-size boxes, 379 boxes past the image edge, one Simuletic image with no label file",
         "Validation stage that fails on structural errors and warns below a small threshold; prepare drops or clips "
         "boxes; the unlabelled image is excluded in params.yaml and reported"],
        ["Risk of test leakage in Simuletic",
         "48 scene variants with near-identical frames; a random split would put the same scene in train and test",
         "Split by scene variant, and validation checks that no variant appears in two splits"],
        ["DVC hashes differed between Windows and Linux",
         "Windows line endings (CRLF) change the file hash",
         "Force LF line endings with .gitattributes; run dvc repro on Linux/Colab; normalise files written on Windows "
         "before dvc commit"],
        ["Very slow DVC transfers, 502 and timeout errors",
         "About 86,000 small files over DagsHub's free HTTP remote",
         "Prefer rebuilding from Kaggle with dvc repro; push and pull with fewer parallel jobs (-j 4)"],
        ["No GPU on our laptops",
         "Full D-Fire training is too slow on CPU",
         "Colab notebooks that clone the repo, run dvc repro, log to MLflow, register the model and push to DVC; v1 "
         "of the baseline was trained on a 10% subset to fit CPU time"],
        ["Docker build hung, then was huge",
         "An apt-get step hung for 27 minutes; the default PyTorch wheel pulls about 2 GB of CUDA libraries",
         "Removed the apt step (headless OpenCV), installed CPU-only PyTorch; later removed PyTorch from the image "
         "entirely (ONNX)"],
        ["CI failed on a fresh install",
         "opentelemetry-api 1.46 breaks FastAPI 0.165; Evidently 0.7 does not import with pandas 3",
         "Pinned opentelemetry-api<1.46 and pandas<3; CI caught both before release"],
        ["A bad merge broke main",
         "Conflict resolution dropped the model loader, the app setup and the CI lint step",
         "A dedicated fix branch and PR (#12) restored them, reviewed by another member"],
        ["Hugging Face hosting not available",
         "Docker Spaces now need a paid PRO subscription",
         "Moved the deployment to Render's free Docker web service"],
        ["<b>Every image got the same answer</b> on the live site (detector: fire, baseline: smoke)",
         "Render's free instance has 512 MB of RAM, too little for PyTorch + YOLO, and had no registry credentials, "
         "so the API silently fell back to placeholder models with fixed outputs",
         "Export both models to ONNX and serve them with onnxruntime and NumPy (about 175 MB RAM); add credentials "
         "on Render; FIREWATCH_REQUIRE_REAL=1 so startup fails instead of serving placeholders; /health shows the "
         "model source and the UI shows a warning banner for placeholders"],
        ["<b>False alarms on everyday photos</b> with the real models (lotus: fire 0.99; neon street: smoke 0.51)",
         "Pre-processing was checked and matched training (ONNX vs PyTorch outputs agree). The real cause was the "
         "model: baseline v1 had seen 10% of the data for 2 epochs and had learned that warm colours mean fire "
         "(34% false alarms on D-Fire normal images); the detector's 0.25 threshold let a 0.29 box through",
         "Serving thresholds (detector 0.40, baseline 0.60). Then retrained the baseline (v2) on the full data with "
         "5,040 hard-negative images and crop augmentation: false alarms fell to 2.2% on D-Fire and 0.8% on "
         "held-out flowers and scenes"],
        ["DVC push from Colab failed for 3 files",
         "A temporary TLS certificate error from Colab to dagshub.com",
         "Rebuilt the hard-negative set locally: the fixed seed gave byte-identical files (same hash as Colab), so the "
         "3 missing files were pushed from a laptop without re-running training"],
        ["v1 and v2 validation scores are not comparable",
         "v2's validation set includes hard negatives, so the register script's \u201cbest val F1\u201d rule would compare "
         "different sets",
         "Register v2 explicitly (--model-dirs) and compare the versions on the same test sets instead"],
    ]
    s.append(table(hurdles, [0.22, 0.38, 0.40], font_size=8.1))

    # ---------------- 12 tools
    s.append(P("12. Tools and platforms", h1))
    s.append(table([
        ["Area", "Tools", "Used for"],
        ["Language", "Python 3.11", "all code"],
        ["Data", "Kaggle API, torchvision datasets, Pillow, pandas, NumPy, PyYAML", "download, prepare and validate data"],
        ["Versioning", "Git, GitHub, DVC, DagsHub storage", "code, data and model versions; pipeline definition"],
        ["Modelling", "PyTorch, torchvision (MobileNetV3), Ultralytics YOLOv8, scikit-learn, matplotlib",
         "training, metrics, plots"],
        ["Experiment tracking", "MLflow (tracking + model registry) hosted on DagsHub", "runs, artifacts, registered versions"],
        ["Model export and serving", "ONNX, onnxruntime, FastAPI, Uvicorn, Pydantic, SQLite", "inference API, web UI, history"],
        ["Monitoring", "prometheus-client, Prometheus, Grafana, Evidently", "metrics, dashboards, drift reports"],
        ["Packaging and CI/CD", "Docker, Docker Compose, GitHub Actions, GitHub Container Registry, ruff, pytest, httpx",
         "image build, tests, publishing"],
        ["Compute and hosting", "Google Colab (T4 GPU), Render (free web service), DagsHub",
         "GPU training, live deployment, storage and MLflow"],
    ], [0.2, 0.47, 0.33], bold_first_col=True))

    # ---------------- 13 testing
    s.append(P("13. Testing", h1))
    s.append(P(
        "62 pytest tests run locally and in CI. They cover the API endpoints with valid and invalid uploads, the "
        "image-labelling rule, alert thresholds and the webhook, the model selector and history storage, the web "
        "pages, Prometheus counters, the model loader (local ONNX preferred, failure when real models are required), "
        "the ONNX pre- and post-processing (letterbox, box decoding, non-maximum suppression, classifier input and "
        "thresholds), Evidently drift on shifted and stable data, the retraining flag and GitHub dispatch (mocked), "
        "and the hard-negative builder (category exclusions, deterministic sampling and 70/15/15 splits). The ONNX "
        "path was also checked against Ultralytics and PyTorch on real images, and the export script refuses to "
        "upload a model whose outputs differ."))

    # ---------------- 14 team
    s.append(P("14. Team and workflow", h1))
    s.append(P(
        "Work was done on feature branches and merged through pull requests reviewed by another member. Raw data, "
        "weights, tokens and .env files never enter Git. The post-Phase 2 fixes are on the branch "
        "<font name='Mono'>fix/real-model-inference</font>."))
    s.append(table([
        ["Member", "Phase 1: data and models", "Phase 2: production"],
        ["Ushnah Khan", "repository, data ingestion and validation, splits, DVC remote",
         "Dockerfile, docker-compose, Docker build fixes, GitHub Actions CI and GHCR publishing, secrets handling"],
        ["Ayesha Muddassir", "MobileNetV3 baseline",
         "FastAPI app, web UI, model selector, alerts, history page, first tests, README and user guide"],
        ["Lamia", "YOLO detector, MLflow tracking and registry, comparison",
         "registry model loader, Prometheus and Grafana, Evidently drift, retraining hook, Render deployment, "
         "architecture"],
    ], [0.17, 0.33, 0.5], bold_first_col=True))

    # ---------------- 15 limits
    s.append(P("15. Limitations and future work", h1))
    s += bullets([
        "Baseline v2 detects fire on only 16 of 30 Simuletic fire images (v1: 25). The hard negatives made it more "
        "cautious about unusual-looking fire. Simuletic is small and possibly synthetic, but this needs more "
        "positive variety (for example more indoor and CCTV fire) in the next training round.",
        "Fog versus smoke and night scenes remain weak spots. The detector misses 199 of 1,186 D-Fire smoke images.",
        "Drift is measured on prediction statistics, not on accuracy, because production images have no labels. "
        "Retraining is requested automatically but run by hand on a GPU.",
        "The free hosting sleeps after 15 minutes without traffic (the first request then takes about a minute) and "
        "resets its disk, so history and drift reports start empty after each restart.",
        "Only single images are supported, not video streams. It is not a certified safety system.",
        "Next steps: merge <font name='Mono'>fix/real-model-inference</font> into main; retrain the detector with the "
        "same hard negatives; add more varied fire images; calibrate thresholds on a validation set; process video "
        "frames.",
    ])

    # ---------------- appendix
    s.append(P("Appendix: reproducing the project", h1))
    s.append(P("With Kaggle and DagsHub credentials set as described in the README:"))
    s += codeblock("""
git clone https://github.com/ushnahkhan/firewatch.git && cd firewatch
python -m venv .venv && .venv\\Scripts\\activate  # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
dvc repro                                    # whole pipeline: data, both models, evaluation, comparison
python -m src.tracking.register              # register the best detector run (alias staging)
python -m src.baseline.register --model-dirs models/baseline
python -m src.tracking.export_onnx           # ONNX export + parity check, uploaded to the registered runs

pip install -r requirements-serve.txt -r requirements-api.txt
python -m uvicorn src.api.main:app --port 8000  # API and web UI on http://localhost:8000
docker compose up --build                    # API + Prometheus (9090) + Grafana (3000)
python -m pytest -q                          # 62 tests
""")
    s.append(P("GPU training runs from <font name='Mono'>notebooks/train_detector_colab.ipynb</font> and "
               "<font name='Mono'>notebooks/train_baseline_colab.ipynb</font> in Google Colab.", small))
    return s


def main():
    doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=1.75 * cm, bottomMargin=1.6 * cm,
                          title="FireWatch: project report", author=CFG["team"],
                          subject="Fire and smoke detection, end-to-end MLOps")
    frame = Frame(MARGIN, 1.6 * cm, W, PAGE_H - 1.75 * cm - 1.6 * cm, id="f", leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
    doc.build(build())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
