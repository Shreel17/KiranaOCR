"""Orchestrate bill preprocessing, segmentation and OCR recognition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from backend.ocr.base import OcrResult
from backend.ocr.line_segmenter import LineSegmenter
from backend.ocr.preprocessing import ImagePreprocessor
from backend.ocr.base import OcrEngine
from backend.ocr.trocr_engine import TrOCREngine


@dataclass(frozen=True)
class RecognizedLine:
    """OCR result associated with its original image coordinates."""

    text: str
    confidence: float | None
    engine: str
    language: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class RecognitionResponse:
    """Complete OCR response for one bill image."""

    lines: list[RecognizedLine]
    full_text: str


class RecognitionService:
    """Coordinate image processing and interchangeable OCR engines."""

    def __init__(
        self,
        engine: OcrEngine | None = None,
        segmenter: LineSegmenter | None = None,
    ) -> None:
        self.engine = engine or TrOCREngine()
        self.segmenter = segmenter or LineSegmenter()

    def recognize_bill(
        self,
        image: Image.Image,
    ) -> RecognitionResponse:
        """Recognize all detected text lines in a bill photograph."""

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image")

        if image.width < 1 or image.height < 1:
            raise ValueError("Bill image must not be empty")

        processed = ImagePreprocessor.preprocess(image)

        detected_lines = self.segmenter.segment(processed)

        results: list[RecognizedLine] = []

        for line in detected_lines:
            # TrOCR accepts one text-line image at a time.
            line_image = Image.fromarray(
                cv2_gray(line.image)
            )

            result: OcrResult = self.engine.recognize(line_image)

            results.append(
                RecognizedLine(
                    text=result.text,
                    confidence=result.confidence,
                    engine=result.engine,
                    language=result.language,
                    x=line.x,
                    y=line.y,
                    width=line.width,
                    height=line.height,
                )
            )

        full_text = "\n".join(
            line.text for line in results if line.text
        )

        return RecognitionResponse(
            lines=results,
            full_text=full_text,
        )


def cv2_gray(image: np.ndarray) -> np.ndarray:
    """Ensure the segmented line is a grayscale NumPy array."""

    if image.ndim != 2:
        raise ValueError("Expected a grayscale text-line image")

    return image
