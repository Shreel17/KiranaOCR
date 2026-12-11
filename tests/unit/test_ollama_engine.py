
import json

import httpx
import pytest
from PIL import Image

from backend.ocr.ollama_engine import (
    OllamaOCREngine,
    OllamaOCRError,
)


def test_parse_structured_bill_response():
    response = {
        "shop_name": "SHREE GENERAL STORE",
        "customer_name": "Rahul",
        "bill_date": "2026-12-08",
        "items": [
            {
                "name": "Rice",
                "quantity": "2kg",
                "unit": None,
                "rate": "60",
                "amount": "120",
            }
        ],
        "total": "315",
        "currency": "INR",
    }

    bill = OllamaOCREngine.parse_response(json.dumps(response))

    assert bill.shop_name == "SHREE GENERAL STORE"
    assert bill.customer_name == "Rahul"
    assert bill.items[0].quantity == 2
    assert bill.items[0].unit == "kg"
    assert bill.items[0].rate == 60
    assert bill.items[0].amount == 120
    assert bill.items[0].price == 120
    assert bill.total == 315


def test_parse_currency_markers():
    assert OllamaOCREngine._decimal("₹1,250.50") == 1250.50
    assert OllamaOCREngine._decimal("Rs. 250") == 250
    assert OllamaOCREngine._decimal("INR 100") == 100


def test_parse_quantity_with_unit():
    quantity, unit = OllamaOCREngine._quantity_and_unit(
        "2.5 litre", None
    )

    assert quantity == 2.5
    assert unit == "litre"


def test_invalid_json_raises_error():
    with pytest.raises(OllamaOCRError, match="invalid JSON"):
        OllamaOCREngine.parse_response("not json")


def test_invalid_amount_raises_error():
    response = {
        "items": [
            {
                "name": "Rice",
                "quantity": "2kg",
                "rate": "sixty",
                "amount": "120",
            }
        ]
    }

    with pytest.raises(OllamaOCRError, match="Invalid numeric"):
        OllamaOCREngine.parse_response(json.dumps(response))


def test_invalid_items_type_raises_error():
    with pytest.raises(OllamaOCRError, match="items"):
        OllamaOCREngine.parse_response(
            json.dumps({"items": "Rice"})
        )


def test_recognize_bill_uses_mocked_ollama_client():
    model_response = {
        "shop_name": "OM STORES",
        "customer_name": "Raj",
        "items": [
            {
                "name": "Oil",
                "quantity": "1L",
                "rate": "160",
                "amount": "160",
            }
        ],
        "total": "160",
        "currency": "INR",
    }

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3-vl:2b-instruct"
        assert payload["stream"] is False
        assert len(payload["images"]) == 1
        return httpx.Response(
            200,
            json={"response": json.dumps(model_response)},
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler)
    )
    engine = OllamaOCREngine(client=client)

    bill = engine.recognize_bill(Image.new("RGB", (100, 100)))

    assert bill.shop_name == "OM STORES"
    assert bill.items[0].name == "Oil"
    assert bill.items[0].amount == 160
    assert bill.total == 160

    client.close()


def test_ollama_http_error_is_wrapped():
    def handler(request):
        return httpx.Response(503, text="Ollama unavailable")

    client = httpx.Client(
        transport=httpx.MockTransport(handler)
    )
    engine = OllamaOCREngine(client=client)

    with pytest.raises(OllamaOCRError, match="recognition failed"):
        engine.recognize_bill(Image.new("RGB", (100, 100)))

    client.close()


def test_non_image_input_is_rejected():
    engine = OllamaOCREngine()

    with pytest.raises(TypeError, match="PIL Image"):
        engine.recognize_bill("not an image")
