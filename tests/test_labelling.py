from src.api.model import image_label


def det(label, conf):
    return {"label": label, "confidence": conf, "box": [0, 0, 1, 1]}


def test_no_detections_is_normal():
    assert image_label([]) == "normal"


def test_fire_detection_is_fire():
    assert image_label([det("fire", 0.8)]) == "fire"


def test_smoke_only_is_smoke():
    assert image_label([det("smoke", 0.6)]) == "smoke"


def test_fire_takes_priority_over_smoke():
    assert image_label([det("smoke", 0.9), det("fire", 0.4)]) == "fire"


def test_low_confidence_ignored():
    assert image_label([det("fire", 0.1)]) == "normal"