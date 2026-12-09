"""Hard-negative data stage (src/data/hardneg.py) and merging extra sources into baseline training."""
import csv

import pytest
from PIL import Image

from src.data import hardneg


def fake_candidates(tmp_path, groups):
    """groups: {(source, category): n}; writes n small images per group."""
    out = []
    for (source, cat), n in groups.items():
        d = tmp_path / "raw" / source / cat.replace("/", "-")
        d.mkdir(parents=True)
        for i in range(n):
            p = d / f"{i:03d}.png"
            Image.new("RGB", (400, 300), (255, 140, 0)).save(p)
            out.append((source, cat, str(p)))
    return out


def test_normalize_category():
    assert hardneg.normalize_category("/b/bazaar/outdoor") == "bazaar/outdoor"
    assert hardneg.normalize_category("/s/sky") == "sky"


def test_fire_like_categories_are_refused():
    with pytest.raises(ValueError, match="volcano"):
        hardneg.check_categories(["sky", "volcano"])
    hardneg.check_categories(["sky", "street"])


def test_configured_categories_are_allowed():
    import yaml
    cats = yaml.safe_load(open("params.yaml"))["data"]["hardneg"]["places_categories"]
    hardneg.check_categories(cats)
    assert len(cats) == len(set(cats))


def test_sample_caps_each_group_and_is_deterministic(tmp_path):
    cands = fake_candidates(tmp_path, {("places", "sky"): 12, ("flowers", "class001"): 3})
    a = hardneg.sample(cands, 5, seed=42)
    assert sum(1 for c in a if c[1] == "sky") == 5
    assert sum(1 for c in a if c[1] == "class001") == 3
    assert a == hardneg.sample(list(reversed(cands)), 5, seed=42)


def test_splits_are_70_15_15_per_category(tmp_path):
    cands = fake_candidates(tmp_path, {("places", "sky"): 20, ("places", "street"): 20})
    assigned = hardneg.assign_splits(cands, (0.7, 0.15, 0.15), seed=42)
    for cat in ("sky", "street"):
        splits = [s for s, it in assigned if it[1] == cat]
        assert (splits.count("train"), splits.count("val"), splits.count("test")) == (14, 3, 3)
    with pytest.raises(ValueError):
        hardneg.assign_splits(cands, (0.7, 0.2, 0.2), seed=42)


def test_write_dataset_labels_everything_normal(tmp_path):
    cands = fake_candidates(tmp_path, {("places", "bazaar/outdoor"): 10, ("flowers", "class051"): 10})
    out = tmp_path / "hardneg"
    stats = hardneg.write_dataset(hardneg.assign_splits(cands, (0.7, 0.15, 0.15), 42), out)
    rows = list(csv.DictReader(open(out / "baseline_labels.csv")))
    assert len(rows) == 20 and {r["label"] for r in rows} == {"normal"}
    assert sum(stats[s]["images"] for s in hardneg.SPLITS) == 20
    for r in rows:
        with Image.open(out / r["image_path"]) as im:
            assert max(im.size) <= hardneg.MAX_SIDE and im.mode == "RGB"


def test_extra_sources_are_merged_as_normal(tmp_path):
    pytest.importorskip("torch")
    from src.baseline.common import CLASS_TO_IDX, read_all_items

    dfire, extra = tmp_path / "dfire", tmp_path / "hardneg"
    for root, rows in ((dfire, [("train", "a.jpg", "fire"), ("train", "b.jpg", "normal"), ("val", "c.jpg", "smoke")]),
                       (extra, [("train", "x.jpg", "normal"), ("test", "y.jpg", "normal")])):
        root.mkdir()
        with open(root / "baseline_labels.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "image_path", "label"])
            w.writerows(rows)
    p = {"subset_fraction": 1.0, "seed": 42, "extra_sources": [str(extra)]}
    items = read_all_items(p, {"processed_dir": str(dfire)}, "train")
    assert sorted(y for _, y in items) == sorted([CLASS_TO_IDX["fire"], CLASS_TO_IDX["normal"], CLASS_TO_IDX["normal"]])
    assert any(str(path).endswith("x.jpg") for path, _ in items)
