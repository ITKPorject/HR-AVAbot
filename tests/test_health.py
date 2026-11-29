from fastapi.testclient import TestClient

from itkhrportal_ai.main import app


def test_health_endpoints_and_request_id() -> None:
    client = TestClient(app)

    response = client.get("/api/v1/health/live", headers={"X-Request-ID": "phase1-test-01"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"] == "phase1-test-01"
    assert client.get("/api/v1/health/ready").json() == {"status": "ready"}