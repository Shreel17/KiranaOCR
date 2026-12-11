"""Local vision-language OCR provider using Ollama."""

from __future__ import annotations

import base64
import json
import re
from decimal import Decimal, InvalidOperation
from io import BytesIO
from typing import Any

import httpx
from PIL import Image

from backend.schemas.bill import BillData, BillItem


class OllamaOCRError(RuntimeError):
    """Raised when local Ollama recognition fails."""


class OllamaOCREngine:
    """Extract structured handwritten bill data with a local vision model."""

    def __init__(
        self,
        model: str = "qwen3-vl:2b-instruct",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.url = f"{base_url.rstrip('/')}/api/generate"
        self.timeout = timeout
        self.client = client

    def recognize_bill(self, image: Image.Image) -> BillData:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        image_buffer = BytesIO()
        image.convert("RGB").save(image_buffer, format="JPEG")
        encoded_image = base64.b64encode(
            image_buffer.getvalue()
        ).decode("ascii")

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "prompt": self._prompt(),
            "images": [encoded_image],
        }

        try:
            if self.client is not None:
                response = self.client.post(
                    self.url,
                    json=payload,
                    timeout=self.timeout,
                )
            else:
                response = httpx.post(
                    self.url,
                    json=payload,
                    timeout=self.timeout,
                )
            response.raise_for_status()
            result = response.json()
            model_output = result.get("response")

            if not isinstance(model_output, str) or not model_output.strip():
                raise OllamaOCRError("Ollama returned an empty response.")

            return self.parse_response(model_output)

        except OllamaOCRError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise OllamaOCRError(
                f"Local Ollama recognition failed: {exc}"
            ) from exc

    @staticmethod
    def _prompt() -> str:
        return """
Read this handwritten Indian kirana shop bill.

Return only valid JSON with this structure:
{
  "shop_name": null,
  "customer_name": null,
  "bill_date": null,
  "items": [
    {
      "name": "Rice",
      "quantity": "2",
      "unit": "kg",
      "rate": "60",
      "amount": "120"
    }
  ],
  "subtotal": null,
  "tax": null,
  "tax_inclusive": null,
  "total": "120",
  "currency": "INR"
}

Rules:
- Read the image carefully, including handwritten digits and columns.
- Preserve the distinction between quantity, rate, and item amount.
- Do not calculate or guess unreadable values.
- Use null when a value cannot be read confidently.
- Do not treat a rate as an item amount.
- Do not invent missing items or totals.
- Use ISO date format YYYY-MM-DD when the date is clear.
- Amounts and quantities must be plain numeric strings.
- Use INR for Indian rupee bills.
- Set tax_inclusive to true only when the bill clearly indicates that tax is already included in the line-item amounts or subtotal.
- Set tax_inclusive to false only when the bill clearly indicates that tax is added on top of the subtotal.
- Use null when the relationship between tax, item amounts, subtotal, and total is unclear, or tax is not shown.
- Never infer tax treatment from the grand total alone.
"""

    @classmethod
    def parse_response(cls, output: str) -> BillData:
        """Convert model JSON into validated bill data."""
        try:
            data: Any = json.loads(output)

            if not isinstance(data, dict):
                raise OllamaOCRError(
                    "Ollama response must be a JSON object."
                )

            raw_items = data.get("items", [])

            if raw_items is None:
                raw_items = []

            if not isinstance(raw_items, list):
                raise OllamaOCRError(
                    "'items' must be a JSON array."
                )

            items = []

            for raw_item in raw_items:
                if not isinstance(raw_item, dict):
                    raise OllamaOCRError(
                        "Each item must be a JSON object."
                    )

                name = raw_item.get("name")

                if not isinstance(name, str) or not name.strip():
                    continue

                quantity, unit = cls._quantity_and_unit(
                    raw_item.get("quantity"),
                    raw_item.get("unit"),
                )

                items.append(
                    BillItem(
                        name=name.strip(),
                        quantity=quantity,
                        unit=unit,
                        rate=cls._decimal(raw_item.get("rate")),
                        amount=cls._decimal(raw_item.get("amount")),
                    )
                )

            return BillData(
                shop_name=cls._optional_text(data.get("shop_name")),
                customer_name=cls._optional_text(
                    data.get("customer_name")
                ),
                bill_date=data.get("bill_date"),
                items=items,
                subtotal=cls._decimal(data.get("subtotal")),
                tax=cls._decimal(data.get("tax")),
                tax_inclusive=cls._optional_bool(data.get("tax_inclusive")),
                total=cls._decimal(data.get("total")),
                currency=data.get("currency") or "INR",
            )

        except OllamaOCRError:
            raise
        except json.JSONDecodeError as exc:
            raise OllamaOCRError(
                "Ollama returned invalid JSON."
            ) from exc
        except (ValueError, TypeError) as exc:
            raise OllamaOCRError(
                f"Ollama returned data that failed validation: {exc}"
            ) from exc

    @staticmethod
    def _optional_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        raise OllamaOCRError("Expected a boolean or null for tax_inclusive.")

    @staticmethod
    def _optional_text(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise OllamaOCRError("Expected a text value.")
        value = value.strip()
        return value or None

    @staticmethod
    def _decimal(value: Any) -> Decimal | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise OllamaOCRError("Boolean values are not valid amounts.")

        text = str(value).strip()
        text = re.sub(r"^(?:₹|Rs\.?|INR)\s*", "", text, flags=re.I)
        text = text.replace(",", "")

        try:
            number = Decimal(text)
        except InvalidOperation as exc:
            raise OllamaOCRError(
                f"Invalid numeric value returned by model: {value!r}"
            ) from exc

        if not number.is_finite():
            raise OllamaOCRError("Numeric values must be finite.")

        return number

    @classmethod
    def _quantity_and_unit(
        cls,
        quantity: Any,
        unit: Any,
    ) -> tuple[Decimal | None, str | None]:
        if quantity is None or quantity == "":
            return None, cls._optional_text(unit)

        if isinstance(quantity, (int, float, Decimal)):
            return cls._decimal(quantity), cls._optional_text(unit)

        if not isinstance(quantity, str):
            raise OllamaOCRError("Invalid quantity value.")

        match = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)?\s*",
            quantity,
        )
        if not match:
            raise OllamaOCRError(
                f"Invalid quantity returned by model: {quantity!r}"
            )

        parsed_unit = match.group(2) or unit
        return (
            cls._decimal(match.group(1)),
            cls._optional_text(parsed_unit),
        )
