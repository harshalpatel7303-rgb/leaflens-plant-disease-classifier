"""Smoke tests: the app starts, predicts on CPU, and rejects invalid input.

Images are generated in memory, so no dataset files are needed.
These are not accuracy tests.
"""
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402
from inference import LABELS, predict  # noqa: E402


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def leaf_like_png():
    image = Image.new("RGB", (256, 256), (60, 140, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Plant disease classification" in response.data


def test_predict_returns_valid_probabilities():
    result = predict(Image.new("RGB", (300, 200), (90, 160, 70)))
    assert result["label"] in LABELS
    assert set(result["probabilities"]) == set(LABELS)
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4
    assert result["time_ms"] > 0


def test_upload_shows_prediction_and_statement(client):
    response = client.post("/", data={"image": (leaf_like_png(), "leaf.png")})
    assert response.status_code == 200
    assert b"model confidence" in response.data
    assert b"not a plant diagnosis" in response.data


@pytest.mark.parametrize("name,data", [("notes.txt", b"not an image"), ("broken.jpg", b"broken JPEG")])
def test_invalid_file_is_rejected_with_message(client, name, data):
    response = client.post("/", data={"image": (io.BytesIO(data), name)})
    assert response.status_code == 400
    assert b"Invalid image" in response.data


def test_missing_file_is_rejected_with_message(client):
    response = client.post("/", data={})
    assert response.status_code == 400
    assert b"Please choose a leaf image" in response.data
