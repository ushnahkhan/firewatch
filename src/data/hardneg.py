"""Stage prepare_hardneg: "normal" images that look like fire or smoke to a colour-driven model.

The Phase 1 baseline called a lotus "fire 0.99" and a neon street "smoke": D-Fire's normal
images are mostly plain outdoor/CCTV scenes, so warm colours alone were enough to say fire.
This stage adds hard negatives, all labelled normal:

  * Oxford Flowers102 (torchvision): yellow/orange/red flowers (lotus, marigold, tiger lily...)
  * Places365 val, 256 px (torchvision): a fixed list of scene categories with sunsets and warm
    skies, neon and city lights, and orange/red objects (see params.yaml data.hardneg)

Scene categories that can really contain fire, smoke or steam are refused (EXCLUDED), so the
"normal" label stays trustworthy. Every category is split 70/15/15 into train/val/test with a
fixed seed. Output: data/processed/hardneg/{train,val,test}/*.jpg, baseline_labels.csv
(same columns as D-Fire's) and reports/hardneg_stats.json.

Usage:
  python -m src.data.hardneg              # download (first run only, ~850 MB) and build
  python -m src.data.hardneg --dry-run    # print the selection plan, no download
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
# Places365 scenes that may show real fire, smoke, steam or haze: never used as "normal".
EXCLUDED = {
    "volcano", "fire_station", "fire_escape", "campsite", "restaurant_kitchen", "pizzeria",
    "sauna", "hot_spring", "industrial_area", "oilrig", "landfill", "construction_site",
    "discotheque", "stage/indoor", "stage/outdoor", "engine_room", "junkyard", "excavation",
    "kitchen", "galley", "fishpond",
}
MAX_SIDE = 256


def normalize_category(name: str) -> str:
    """Places365 names look like '/b/bazaar/outdoor'; drop the '/b/' prefix."""
    parts = name.strip("/").split("/")
    return "/".join(parts[1:]) if len(parts) > 1 and len(parts[0]) == 1 else "/".join(parts)


def check_categories(categories: list[str]) -> None:
    bad = sorted(set(categories) & EXCLUDED)
    if bad:
        raise ValueError(f"categories that may contain real fire/smoke are not allowed as normal: {bad}")


def sample(candidates: list[tuple[str, str, str]], per_group: int, seed: int) -> list[tuple[str, str, str]]:
    """candidates: (source, category, path). Keep at most per_group per (source, category),
    chosen with a fixed seed; output order is deterministic."""
    groups = defaultdict(list)
    for c in candidates:
        groups[(c[0], c[1])].append(c)
    rng = random.Random(seed)
    out = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda c: c[2])
        rng.shuffle(items)
        out += items[:per_group]
    return out


def assign_splits(items: list[tuple[str, str, str]], ratios, seed: int) -> list[tuple[str, tuple[str, str, str]]]:
    """Split each (source, category) group by ratios (train, val, test), so every category
    appears in every split. Returns [(split, item)]."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {ratios}")
    groups = defaultdict(list)
    for it in items:
        groups[(it[0], it[1])].append(it)
    rng = random.Random(seed + 1)
    out = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda c: c[2])
        rng.shuffle(g)
        n = len(g)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        for i, it in enumerate(g):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            out.append((split, it))
    return out


def write_dataset(assigned, out_dir: Path) -> dict:
    """Resize (long side MAX_SIDE), save as JPEG, write baseline_labels.csv; return stats."""
    from PIL import Image

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for s in SPLITS:
        (out_dir / s).mkdir(parents=True)
    rows, counter = [], Counter()
    stats = {s: {"images": 0, "by_source": Counter(), "by_category": Counter()} for s in SPLITS}
    for split, (source, category, path) in assigned:
        key = f"{source}_{category.replace('/', '-')}"
        counter[(split, key)] += 1
        name = f"{key}_{counter[(split, key)]:04d}.jpg"
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            im.save(out_dir / split / name, quality=92)
        rows.append((split, f"{split}/{name}", "normal"))
        st = stats[split]
        st["images"] += 1
        st["by_source"][source] += 1
        st["by_category"][f"{source}:{category}"] += 1
    with open(out_dir / "baseline_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image_path", "label"])
        w.writerows(rows)
    return {s: {"images": v["images"], "by_source": dict(v["by_source"]),
                "by_category": dict(sorted(v["by_category"].items()))} for s, v in stats.items()}


# ---------------------------------------------------------------- sources (download)
def places_candidates(raw: Path, categories: list[str]):
    from torchvision.datasets import Places365

    root = raw / "places365"
    root.mkdir(parents=True, exist_ok=True)
    ds = Places365(str(root), split="val", small=True, download=True)  # skips files already present
    names = [normalize_category(c) for c in ds.classes]
    missing = sorted(set(categories) - set(names))
    if missing:
        raise ValueError(f"unknown Places365 categories: {missing}")
    wanted = set(categories)
    return [("places", names[t], p) for p, t in ds.imgs if names[t] in wanted]


def flowers_candidates(raw: Path):
    from torchvision.datasets import Flowers102

    out = []
    for split in ("train", "val", "test"):  # pool all of Flowers102; we split it ourselves
        ds = Flowers102(str(raw / "flowers102"), split=split, download=True)
        out += [("flowers", f"class{int(label):03d}", str(path))
                for path, label in zip(ds._image_files, ds._labels)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan, do not download")
    args = ap.parse_args()
    import yaml

    P = yaml.safe_load(open("params.yaml"))["data"]["hardneg"]
    cats = P["places_categories"]
    check_categories(cats)
    ratios = tuple(P["split"])
    print(f"Places365: {len(cats)} categories x {P['places_per_category']} images; "
          f"Flowers102: 102 classes x {P['flowers_per_class']} images; split {ratios}")
    if args.dry_run:
        print("\n".join(f"  {c}" for c in cats))
        return

    raw, out = Path(P["raw_dir"]), Path(P["out_dir"])
    places = sample(places_candidates(raw, cats), P["places_per_category"], P["seed"])
    flowers = sample(flowers_candidates(raw), P["flowers_per_class"], P["seed"])
    assigned = assign_splits(places + flowers, ratios, P["seed"])
    stats = write_dataset(assigned, out)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/hardneg_stats.json").write_text(json.dumps(stats, indent=2))
    print({s: stats[s]["images"] for s in SPLITS}, {s: stats[s]["by_source"] for s in SPLITS})


if __name__ == "__main__":
    main()
