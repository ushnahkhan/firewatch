from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_ui_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "FireWatch" in r.text