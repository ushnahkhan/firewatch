import pytest


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Every test gets its own history DB and a clean alert configuration."""
    monkeypatch.setenv("FIREWATCH_DB", str(tmp_path / "test_history.db"))
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("ALERT_THRESHOLD", raising=False)
    # tests run on the placeholder models, even in a shell that has the real-model settings
    for var in ("FIREWATCH_REQUIRE_REAL", "FIREWATCH_WEIGHTS_DIR", "MLFLOW_TRACKING_URI",
                "FIREWATCH_CONF_DETECTOR", "FIREWATCH_CONF_BASELINE"):
        monkeypatch.delenv(var, raising=False)