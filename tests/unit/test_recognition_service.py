
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from backend.ocr.recognition_service import RecognitionService


class FakeSegmenter:
    def segment(self, image):
        return [
            SimpleNamespace(
                image=np.zeros((30, 100), dtype=np.uint8),
                x=10,
                y=20,
                width=100,
                height=30,
            ),
            SimpleNamespace(
                image=np.zeros((30, 120), dtype=np.uint8),
                x=10,
                y=70,
                width=120,
                height=30,
            ),
        ]


class FakeOcrEngine:
    def __init__(self):
        self.call_count = 0

    def recognize(self, image):
        self.call_count += 1

        text = (
            "Milk 2 litre Rs 60"
            if self.call_count == 1
            else "Total Rs 60"
        )

        return SimpleNamespace(
            text=text,
            confidence=0.98,
            engine="fake-ocr",
            language="en",
        )


def test_recognizes_segmented_lines_and_builds_full_text():
    engine = FakeOcrEngine()

    service = RecognitionService(
        engine=engine,
        segmenter=FakeSegmenter(),
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.recognize_bill(image)

    assert len(result.lines) == 2
    assert result.full_text == (
        "Milk 2 litre Rs 60\n"
        "Total Rs 60"
    )
    assert engine.call_count == 2


def test_preserves_line_coordinates_and_metadata():
    service = RecognitionService(
        engine=FakeOcrEngine(),
        segmenter=FakeSegmenter(),
    )

    result = service.recognize_bill(
        Image.new("RGB", (800, 600), "white")
    )

    first = result.lines[0]

    assert first.text == "Milk 2 litre Rs 60"
    assert first.confidence == 0.98
    assert first.engine == "fake-ocr"
    assert first.language == "en"
    assert (first.x, first.y, first.width, first.height) == (
        10, 20, 100, 30
    )


def test_blank_image_returns_empty_recognition():
    class EmptySegmenter:
        def segment(self, image):
            return []

    service = RecognitionService(
        engine=FakeOcrEngine(),
        segmenter=EmptySegmenter(),
    )

    result = service.recognize_bill(
        Image.new("RGB", (800, 600), "white")
    )

    assert result.lines == []
    assert result.full_text == ""


def test_rejects_non_image_input():
    service = RecognitionService(
        engine=FakeOcrEngine(),
        segmenter=FakeSegmenter(),
    )

    with pytest.raises(TypeError, match="PIL Image"):
        service.recognize_bill("not an image")
