
"""Recognize numeric table cells using focused OCR crops."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from backend.ocr.numeric_cropper import NumericCropper
from backend.ocr.paddle_engine import PaddleOCREngine
from backend.ocr.table_reconstructor import (
    ReconstructedRow,
    ReconstructedCell,
)
from backend.ocr.paddle_engine import PaddleRecognizedText


@dataclass(frozen=True)
class NumericCellResult:
    """Original and focused OCR results for one numeric cell."""

    row_index: int
    item_name: str | None
    column: str
    original_text: str
    recognized_text: str
    crop_box: tuple[int, int, int, int]


class NumericCellRecognizer:
    """Run focused OCR on reconstructed rate and amount cells."""

    NUMERIC_COLUMNS = ("rate", "amount")

    def __init__(
        self,
        engine: PaddleOCREngine,
        cropper: NumericCropper | None = None,
    ) -> None:
        self.engine = engine
        self.cropper = cropper or NumericCropper()

    def recognize_rows(
        self,
        image: Image.Image,
        rows: list[ReconstructedRow],
        headers: list[PaddleRecognizedText],
    ) -> list[NumericCellResult]:
        """Recognize numeric cells without modifying reconstructed rows."""

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        results: list[NumericCellResult] = []

        for row_index, row in enumerate(rows):
            if row.row_type not in {"item", "total"}:
                continue

            item_cell = row.cells.get("item")
            item_name = item_cell.text if item_cell else None

            crops = self.cropper.create_row_crops(
                row=row,
                headers=headers,
                image_size=image.size,
            )

            for crop in crops:
                original_cell: ReconstructedCell | None = (
                    row.cells.get(crop.column)
                )

                if original_cell is None:
                    continue

                recognized_text = self.engine.recognize_numeric_crop(
                    image=image,
                    box=crop.box,
                )

                results.append(
                    NumericCellResult(
                        row_index=row_index,
                        item_name=item_name,
                        column=crop.column,
                        original_text=original_cell.text,
                        recognized_text=recognized_text,
                        crop_box=crop.box,
                    )
                )

        return results
