import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from backend.ocr.paddle_engine import PaddleOCREngine


@pytest.fixture
def mocked_engine():
    mock_ocr = MagicMock()
    paddleocr_module = MagicMock()
    paddleocr_module.PaddleOCR.return_value = mock_ocr

    with patch.dict(sys.modules, {"paddleocr": paddleocr_module}):
        engine = PaddleOCREngine()
        yield engine, mock_ocr


def test_numeric_crop_returns_recognized_digits(mocked_engine):
    engine, mock_ocr = mocked_engine
    mock_ocr.predict.return_value = [{"rec_texts": ["120"]}]

    image = Image.new("RGB", (100, 40), "white")

    result = engine.recognize_numeric_crop(
        image,
        (0, 0, 100, 40),
    )

    assert result == "120"


def test_numeric_crop_trims_and_resizes_image(mocked_engine):
    engine, mock_ocr = mocked_engine
    mock_ocr.predict.return_value = [{"rec_texts": ["120"]}]

    image = Image.new("RGB", (100, 40), "white")

    engine.recognize_numeric_crop(
        image,
        (0, 0, 100, 40),
        left_trim=35,
        scale=3,
    )

    processed_image = mock_ocr.predict.call_args.args[0]

    assert isinstance(processed_image, np.ndarray)
    assert processed_image.shape == (120, 195, 3)


def test_numeric_crop_returns_empty_when_no_results(mocked_engine):
    engine, mock_ocr = mocked_engine
    mock_ocr.predict.return_value = []

    image = Image.new("RGB", (100, 40), "white")

    result = engine.recognize_numeric_crop(
        image,
        (0, 0, 100, 40),
    )

    assert result == ""


@pytest.mark.parametrize("left_trim", [-1, 100])
def test_numeric_crop_rejects_invalid_left_trim(
    mocked_engine,
    left_trim,
):
    engine, _ = mocked_engine
    image = Image.new("RGB", (100, 40), "white")

    with pytest.raises(ValueError):
        engine.recognize_numeric_crop(
            image,
            (0, 0, 100, 40),
            left_trim=left_trim,
        )


@pytest.mark.parametrize("scale", [0, -1])
def test_numeric_crop_rejects_invalid_scale(
    mocked_engine,
    scale,
):
    engine, _ = mocked_engine
    image = Image.new("RGB", (100, 40), "white")

    with pytest.raises(ValueError, match="scale"):
        engine.recognize_numeric_crop(
            image,
            (0, 0, 100, 40),
            scale=scale,
        )


def test_numeric_crop_rejects_invalid_coordinates(mocked_engine):
    engine, _ = mocked_engine
    image = Image.new("RGB", (100, 40), "white")

    with pytest.raises(ValueError, match="Crop coordinates"):
        engine.recognize_numeric_crop(
            image,
            (0, 0, 120, 40),
        )


def test_numeric_crop_rejects_non_image_input(mocked_engine):
    engine, _ = mocked_engine

    with pytest.raises(TypeError, match="PIL Image"):
        engine.recognize_numeric_crop(
            "not an image",
            (0, 0, 10, 10),
        )


def test_full_page_recognition_returns_text_and_coordinates(mocked_engine):
    engine, mock_ocr = mocked_engine

    mock_ocr.predict.return_value = [
        {
            "rec_texts": ["Shree General Store", "Milk Rs 60"],
            "rec_scores": [0.98, 0.95],
            "rec_boxes": [
                [10, 20, 200, 50],
                [10, 70, 150, 100],
            ],
        }
    ]

    image = Image.new("RGB", (800, 600), "white")
    result = engine.recognize_bill(image)

    assert result.full_text == "Shree General Store\nMilk Rs 60"
    assert len(result.lines) == 2

    first = result.lines[0]
    assert first.text == "Shree General Store"
    assert first.confidence == pytest.approx(0.98)
    assert (first.x, first.y, first.width, first.height) == (
        10, 20, 190, 30
    )


def test_full_page_recognition_returns_empty_response(mocked_engine):
    engine, mock_ocr = mocked_engine
    mock_ocr.predict.return_value = []

    image = Image.new("RGB", (800, 600), "white")
    result = engine.recognize_bill(image)

    assert result.lines == []
    assert result.full_text == ""


def test_full_page_recognition_rejects_non_image(mocked_engine):
    engine, _ = mocked_engine

    with pytest.raises(TypeError, match="PIL Image"):
        engine.recognize_bill("not an image")


def test_full_page_recognition_rejects_empty_image(mocked_engine):
    engine, _ = mocked_engine

    image = Image.new("RGB", (0, 0))

    with pytest.raises(ValueError, match="empty"):
        engine.recognize_bill(image)
def test_numeric_crop_preserves_full_width_by_default(mocked_engine):
    engine, mock_ocr = mocked_engine
    mock_ocr.predict.return_value = [{"rec_texts": ["200"]}]

    image = Image.new("RGB", (100, 40), "white")

    result = engine.recognize_numeric_crop(
        image,
        (0, 0, 100, 40),
    )

    processed_image = mock_ocr.predict.call_args.args[0]

    assert result == "200"
    assert processed_image.shape == (120, 300, 3)
