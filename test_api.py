import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from sqlalchemy import delete

from api import create_app
from database import RequestLog
from model import SAMPLE


@pytest.fixture
def client(tmp_path):
    # TEST_DATABASE_URL must point to a dedicated test database.
    url = os.getenv("TEST_DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    with TestClient(create_app(url)) as c:
        with Session(c.app.state.engine) as s, s.begin():
            s.execute(delete(RequestLog))
        yield c


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_prediction(client, version):
    response = client.post("/predict", params={"version": version}, json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    p, label = {"v1": (0.32493156, 0), "v2": (0.39613250, 0)}[version]
    assert body["probability"] == pytest.approx(p)
    assert body["label"] == label and body["model_version"] == version
    assert body["request_id"] == response.headers["X-Request-ID"]
    with Session(client.app.state.engine) as s:
        log = s.get(RequestLog, body["request_id"])
        assert (log.model_version, log.prediction, log.status) == (version, label, 200)
        assert log.timestamp and log.latency_ms > 0


@pytest.mark.parametrize("payload", [{}, {**SAMPLE,"active_days":31}, {**SAMPLE,"extra":1}])
def test_invalid(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    with Session(client.app.state.engine) as s:
        assert s.get(RequestLog, r.headers["X-Request-ID"]).error_type == "validation"


def test_routes(client):
    assert client.get("/health").json()["alive"]
    assert client.get("/ready").json()["ready"]
    assert client.get("/models").json()["versions"] == ["v1","v2"]
    assert client.post("/predict?version=missing", json=SAMPLE).status_code == 404


def test_summary(client):
    if client.app.state.engine.dialect.name != "postgresql":
        pytest.skip("PostgreSQL percentile integration test")
    label = client.post("/predict", json=SAMPLE).json()["label"]
    client.post("/predict", json={})
    row, = client.get("/metrics/summary").json()
    assert row["requests"] == 2 and float(row["error_rate"]) == 0.5
    assert float(row["predicted_positive_rate"]) == label
    assert 0 < row["p50_ms"] <= row["p95_ms"]
