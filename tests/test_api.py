"""API tests on the synthetic fixture (no network, no LLM)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from entry_radar import explain
from entry_radar.api.main import create_app
from entry_radar.api.service import DEMO_DIR, Radar

TODAY = pd.Timestamp("2026-11-26")


@pytest.fixture(scope="module")
def client():
    app = create_app(Radar.load(DEMO_DIR, today=TODAY))
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["drugs"] > 0


def test_list_and_filter(client):
    everything = client.get("/drugs", params={"limit": 500}).json()
    assert everything["total"] == len(everything["items"]) > 0
    protected = client.get("/drugs", params={"status": "Protected"}).json()
    assert protected["total"] > 0 and all(i["status"] == "Protected" for i in protected["items"])


def test_pagination_and_sort(client):
    page = client.get("/drugs", params={"limit": 2, "offset": 1, "sort": "trade_name"}).json()
    assert page["limit"] == 2 and len(page["items"]) <= 2
    names = [i["trade_name"] for i in client.get("/drugs", params={"sort": "trade_name", "limit": 500}).json()["items"]]
    assert names == sorted(names)


def test_search(client):
    hit = client.get("/drugs", params={"q": "gammafen"}).json()
    assert [i["appl_no"] for i in hit["items"]] == ["000003"]


def test_bad_params_rejected(client):
    assert client.get("/drugs", params={"limit": 0}).status_code == 422
    assert client.get("/drugs", params={"sort": "nonsense"}).status_code == 422


def test_drug_detail(client):
    r = client.get("/drugs/000001")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "Protected" and body["entry_all_listed"] == "2033-08-15"
    assert "Earliest generic entry" in body["brief"]


def test_unknown_drug_404(client):
    assert client.get("/drugs/999999").status_code == 404
    assert client.post("/drugs/999999/explain").status_code == 404


def test_explain_falls_back_to_verified_brief(client, monkeypatch):
    monkeypatch.setattr(explain, "available", lambda: (False, "no llm"))
    r = client.post("/drugs/000001/explain", params={"generate": True})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "brief" and body["verified"] is True
    assert "not legal advice" in body["text"]
