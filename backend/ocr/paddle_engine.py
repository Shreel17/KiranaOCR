
"""Full-page handwritten bill OCR using PaddleOCR."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PaddleRecognizedText:
    """A recognized text region and its bounding box."""

    text: str
    confidence: float | None
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class PaddleRecognitionResponse:
    """Full-page PaddleOCR recognition output."""

    lines: list[PaddleRecognizedText]
    full_text: str


class PaddleOCREngine:
    """Detect and recognize text directly from a complete bill image."""

    def __init__(
        self,
        language: str = "en",
        use_gpu: bool = False,
    ) -> None:
        if not language.strip():
            raise ValueError("language must not be empty")

        if use_gpu:
            raise ValueError(
                "This PaddleOCR experiment currently supports CPU only."
            )

        # Lazy import: PaddleOCR is loaded only when this engine is created.
        from paddleocr import PaddleOCR

        self.language = language
        self.engine_name = "paddleocr-pp-ocrv6"
        self._predict_lock = Lock()

        self._ocr = PaddleOCR(
            lang=language,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def _predict(self, image: np.ndarray) -> Any:
        """Serialize access to the shared PaddleOCR engine."""
        with self._predict_lock:
            return self._ocr.predict(image)

    def recognize_bill(
        self,
        image: Image.Image,
    ) -> PaddleRecognitionResponse:
        """Recognize all detected text regions in a complete bill."""

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image")

        if image.width < 1 or image.height < 1:
            raise ValueError("Bill image must not be empty")

        rgb_image = np.asarray(image.convert("RGB"))

        raw_results = self._predict(rgb_image)

        if not raw_results:
            return PaddleRecognitionResponse(
                lines=[],
                full_text="",
            )

        result: Any = raw_results[0]

        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        boxes = result.get("rec_boxes", [])

        recognized: list[PaddleRecognizedText] = []

        for index, text in enumerate(texts):
            text = str(text).strip()

            if not text:
                continue

            confidence = (
                float(scores[index])
                if index < len(scores)
                else None
            )

            if index < len(boxes):
                x1, y1, x2, y2 = map(
                    int,
                    boxes[index],
                )

                x = min(x1, x2)
                y = min(y1, y2)
                width = abs(x2 - x1)
                height = abs(y2 - y1)
            else:
                x = y = width = height = 0

            recognized.append(
                PaddleRecognizedText(
                    text=text,
                    confidence=confidence,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                )
            )

        # Reading order: group regions into approximate rows, then
        # sort from left to right within each row.
        recognized.sort(key=lambda item: (item.y, item.x))

        full_text = "\n".join(
            item.text for item in recognized
        )

        return PaddleRecognitionResponse(
            lines=recognized,
            full_text=full_text,
        )



    def recognize_crop(
        self,
        image: Image.Image,
        box: tuple[int, int, int, int],
    ) -> str:
        """Recognize text inside a selected image region."""

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image")

        x1, y1, x2, y2 = box

        if not (
            0 <= x1 < x2 <= image.width
            and 0 <= y1 < y2 <= image.height
        ):
            raise ValueError("Crop coordinates are outside the image")

        crop = image.crop(box).convert("RGB")
        crop_array = np.asarray(crop)

        raw_results = self._predict(crop_array)

        if not raw_results:
            return ""

        result = raw_results[0]
        texts = result.get("rec_texts", [])

        return " ".join(
            str(text).strip()
            for text in texts
            if str(text).strip()
        )


    def recognize_numeric_crop(
        self,
        image: Image.Image,
        box: tuple[int, int, int, int],
        left_trim: int = 0,
        scale: int = 3,
    ) -> str:
        """Recognize numeric text, optionally trimming a leading symbol."""

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image")

        if left_trim < 0:
            raise ValueError("left_trim cannot be negative")

        if scale < 1:
            raise ValueError("scale must be at least 1")

        x1, y1, x2, y2 = box

        if not (
            0 <= x1 < x2 <= image.width
            and 0 <= y1 < y2 <= image.height
        ):
            raise ValueError("Crop coordinates are outside the image")

        crop = image.crop(box).convert("RGB")

        if left_trim >= crop.width:
            raise ValueError("left_trim must be smaller than crop width")

        # Remove the leading currency symbol.
        digit_region = crop.crop(
            (left_trim, 0, crop.width, crop.height)
        )

        # Enlarge the handwritten digits.
        if scale > 1:
            digit_region = digit_region.resize(
                (
                    digit_region.width * scale,
                    digit_region.height * scale,
                ),
                Image.Resampling.LANCZOS,
            )

        crop_array = np.asarray(digit_region)
        raw_results = self._predict(crop_array)

        if not raw_results:
            return ""

        result = raw_results[0]
        texts = result.get("rec_texts", [])

        return " ".join(
            str(text).strip()
            for text in texts
            if str(text).strip()
        )
