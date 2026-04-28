from fastapi.testclient import TestClient

from face_alg.main import app


def test_stream_lifecycle_and_events():
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200

        devices = client.get("/devices/usb-cameras")
        assert devices.status_code == 200
        assert "devices" in devices.json()

        model_status = client.get("/models/status")
        assert model_status.status_code == 200
        assert "models" in model_status.json()

        enroll = client.post("/faces/enroll", json={"name": "bob", "images": ["abc"], "meta": {}})
        assert enroll.status_code == 200

        face_list = client.get("/faces")
        assert face_list.status_code == 200
        assert len(face_list.json()) >= 1

        resp = client.post("/streams", json={"stream_type": "usb", "source": "0", "name": "cam0"})
        assert resp.status_code == 200
        stream_id = resp.json()["stream_id"]

        streams = client.get("/streams")
        assert streams.status_code == 200
        assert any(item["stream_id"] == stream_id for item in streams.json())

        metrics = client.get(f"/streams/{stream_id}/metrics")
        assert metrics.status_code == 200

        events = client.get(f"/events?stream_id={stream_id}&limit=5")
        assert events.status_code == 200
        assert "events" in events.json()

        stop = client.delete(f"/streams/{stream_id}")
        assert stop.status_code == 200
