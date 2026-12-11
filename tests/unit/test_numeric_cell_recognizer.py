
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.ocr.numeric_cell_recognizer import NumericCellRecognizer
from backend.ocr.numeric_cropper import NumericCropper
from backend.ocr.paddle_engine import PaddleRecognizedText
from backend.ocr.table_reconstructor import (
    ReconstructedCell,
    ReconstructedRow,
)


@pytest.fixture
def image():
    return Image.new("RGB", (1200, 900), "white")


@pytest.fixture
def headers():
    return [
        PaddleRecognizedText("Rate", 0.99, 600, 100, 80, 30),
        PaddleRecognizedText("Amount", 0.99, 900, 100, 100, 30),
    ]


@pytest.fixture
def rows():
    return [
        ReconstructedRow(
            cells={
                "item": ReconstructedCell(
                    "Rice", 0.98, "item", 100, 200, 100, 40
                ),
                "rate": ReconstructedCell(
                    "£60", 0.75, "rate", 620, 200, 50, 40
                ),
                "amount": ReconstructedCell(
                    "2120", 0.70, "amount", 920, 200, 60, 40
                ),
            },
            row_type="item",
        ),
        ReconstructedRow(
            cells={
                "item": ReconstructedCell(
                    "Total", 0.95, "item", 100, 700, 100, 40
                ),
                "amount": ReconstructedCell(
                    "E315", 0.65, "amount", 920, 700, 60, 40
                ),
            },
            row_type="total",
        ),
        ReconstructedRow(
            cells={
                "item": ReconstructedCell(
                    "Footer", 0.95, "item", 100, 800, 100, 40
                ),
            },
            row_type="other",
        ),
    ]


def test_recognizes_rate_and_amount_cells(image, headers, rows):
    engine = Mock()
    engine.recognize_numeric_crop.side_effect = ["60", "120", "315"]

    recognizer = NumericCellRecognizer(
        engine=engine,
        cropper=NumericCropper(),
    )

    results = recognizer.recognize_rows(image, rows, headers)

    assert len(results) == 3
    assert [(r.column, r.recognized_text) for r in results] == [
        ("rate", "60"),
        ("amount", "120"),
        ("amount", "315"),
    ]

    assert engine.recognize_numeric_crop.call_count == 3


def test_preserves_original_ocr_values(image, headers, rows):
    engine = Mock()
    engine.recognize_numeric_crop.return_value = "60"

    recognizer = NumericCellRecognizer(engine)

    original_rate = rows[0].cells["rate"].text
    original_amount = rows[0].cells["amount"].text

    results = recognizer.recognize_rows(image, rows, headers)

    assert rows[0].cells["rate"].text == original_rate
    assert rows[0].cells["amount"].text == original_amount
    assert results[0].original_text == "£60"
    assert results[0].recognized_text == "60"


def test_records_item_name_and_crop_coordinates(image, headers, rows):
    engine = Mock()
    engine.recognize_numeric_crop.return_value = "60"

    recognizer = NumericCellRecognizer(engine)

    results = recognizer.recognize_rows(image, rows, headers)

    assert results[0].item_name == "Rice"
    assert results[0].column == "rate"
    assert len(results[0].crop_box) == 4


def test_skips_rows_without_numeric_cells(image, headers):
    engine = Mock()

    rows = [
        ReconstructedRow(
            cells={
                "item": ReconstructedCell(
                    "Footer", 0.9, "item", 100, 800, 100, 40
                )
            },
            row_type="other",
        )
    ]

    recognizer = NumericCellRecognizer(engine)

    assert recognizer.recognize_rows(image, rows, headers) == []
    engine.recognize_numeric_crop.assert_not_called()


def test_rejects_non_image_input(headers, rows):
    recognizer = NumericCellRecognizer(Mock())

    with pytest.raises(TypeError, match="PIL Image"):
        recognizer.recognize_rows("not an image", rows, headers)
