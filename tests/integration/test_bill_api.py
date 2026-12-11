from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from io import BytesIO

from backend.api.routes.bills import router
from backend.services.bill_processing_service import (
    BillProcessingService,
)
from backend.api.routes import bills as bills_routes

class FakeRecognitionService:
    def recognize_bill(self, image):
        return SimpleNamespace(
            full_text=(
                "Shree General Store\n"
                "Date 10 December 2026\n"
                "Milk 2 litre Rs 60\n"
                "Sugar 1 kg Rs 50\n"
                "Total Rs 110"
            )
        )


app = FastAPI()
app.include_router(router)

app.state.bill_processing_service = BillProcessingService(
    recognition_service=FakeRecognitionService()
)

client = TestClient(app)


def create_test_image():
    image = Image.new("RGB", (300, 200), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_process_bill_upload():
    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "bill.png",
                create_test_image(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["bill"]["shop_name"] == "Shree General Store"
    assert len(data["bill"]["items"]) == 2
    assert data["bill"]["total"] == "110"
    assert data["validation"]["is_valid"] is True


def test_reject_unsupported_content_type():
    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "bill.txt",
                b"not an image",
                "text/plain",
            )
        },
    )

    assert response.status_code == 415


def test_reject_invalid_image():
    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "bill.png",
                b"invalid image data",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_reject_empty_image():
    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_reject_unsupported_actual_image_format():
    buffer = BytesIO()
    Image.new("RGB", (100, 100), "white").save(
        buffer,
        format="GIF",
    )
    buffer.seek(0)

    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "bill.png",
                buffer,
                "image/png",
            )
        },
    )

    assert response.status_code == 415


def test_reject_image_exceeding_pixel_limit(monkeypatch):
    monkeypatch.setattr(
        bills_routes,
        "MAX_IMAGE_PIXELS",
        100,
    )

    buffer = BytesIO()
    Image.new("RGB", (20, 20), "white").save(
        buffer,
        format="PNG",
    )
    buffer.seek(0)

    response = client.post(
        "/api/v1/bills/process",
        files={
            "file": (
                "large.png",
                buffer,
                "image/png",
            )
        },
    )

    assert response.status_code == 413
