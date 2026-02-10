import pytest
import httpx
from fastapi.testclient import TestClient
import time
from redis import Redis
from main import app

BASE_URL = "http://localhost:8000"
client = TestClient(app)

@pytest.fixture(scope="session", autouse = True)
def clean_redis_once():
    r = Redis(host='redis', port = 6379)
    r.flushall()
    yield

@pytest.mark.unit
def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"

@pytest.mark.unit
def test_wrong_format():
    response = client.post("/transcribe?file_path=test.txt")
    assert response.status_code == 400
    assert "wrong file format" in response.json()["detail"]

@pytest.mark.unit
def test_transcribe():
    test_path = "/app/download_16.mp4"
    response = client.post(f"/transcribe?file_path={test_path}")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "queued"
    assert "job_id" in data

@pytest.mark.integration
def test_succesfull_transcribe():
    test_path = "/app/download_16.mp4"
    model_size = "medium"
    device = "cuda"
    with httpx.Client(base_url = BASE_URL) as client:
        post_response = client.post(f"/transcribe?file_path={test_path}&model_size={model_size}&device={device}")
        assert post_response.status_code == 200
        job_id = post_response.json()["job_id"]
        attempts = 60
        completed = False
        for i in range(attempts):
            response = client.get(f"/results/{job_id}")
            assert response.status_code == 200
            data = response.json()
            if data["status"] == "completed":
                assert len(data["transcription"]) >0  
                completed = True
                break
            if data["status"] == "failed":
                pytest.fail(f"Taska failed by worker: {data.get('message')}")
                break
            time.sleep(10)
        assert completed, "Failed"
@pytest.mark.integration
def test_cached_transcribe():
    test_path = "/app/download_16.mp4"
    model_size = "medium"
    device = "cpu"
    with httpx.Client(base_url = BASE_URL) as client:
        post_response = client.post(f"/transcribe?file_path={test_path}&model_size={model_size}&device={device}")
        assert post_response.status_code == 200
        data = post_response.json()
        assert data["status"] == "completed"
        assert data["job_id"] == "cached"
        assert "transcription" in data