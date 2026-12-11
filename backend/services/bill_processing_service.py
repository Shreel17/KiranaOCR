
"""End-to-end bill processing orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image
from typing import TYPE_CHECKING

from backend.extraction.bill_extractor import BillExtractor
from backend.ocr.numeric_cell_recognizer import NumericCellRecognizer
from backend.ocr.paddle_engine import PaddleOCREngine
if TYPE_CHECKING:
    from backend.ocr.recognition_service import RecognitionService
from backend.ocr.table_reconstructor import TableReconstructor
from backend.schemas.bill import BillData
from backend.validation.bill_validator import (
    BillValidator,
    ValidationResult,
)


@dataclass(frozen=True)
class BillProcessingResponse:
    """Combined OCR, extraction and validation response."""

    recognized_text: str
    bill: BillData
    validation: ValidationResult


class BillProcessingService:
    """Coordinate the complete bill-processing workflow."""


    def __init__(
        self,
        recognition_service: RecognitionService | None = None,
        bill_extractor: BillExtractor | None = None,
        bill_validator: BillValidator | None = None,
        paddle_engine: PaddleOCREngine | None = None,
        table_reconstructor: TableReconstructor | None = None,
        numeric_cell_recognizer: NumericCellRecognizer | None = None,
    ) -> None:
        self.paddle_engine = paddle_engine

        self.recognition_service = recognition_service

        if (
            self.paddle_engine is None
            and self.recognition_service is None
        ):
            from backend.ocr.recognition_service import RecognitionService

            self.recognition_service = RecognitionService()

        self.bill_extractor = bill_extractor or BillExtractor()
        self.bill_validator = bill_validator or BillValidator()

        self.table_reconstructor = (
            table_reconstructor or TableReconstructor()
        )

        self.numeric_cell_recognizer = numeric_cell_recognizer


    def process(self, image: Image.Image) -> BillProcessingResponse:
        """Process a bill using the configured OCR workflow."""

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        if self.paddle_engine is None:
            recognition = self.recognition_service.recognize_bill(
                image
            )

            bill = self.bill_extractor.extract(
                recognition.full_text
            )

            recognized_text = recognition.full_text

        else:
            recognition = self.paddle_engine.recognize_bill(image)

            rows = self.table_reconstructor.reconstruct(
                recognition.lines
            )

            numeric_results = []

            if self.numeric_cell_recognizer is not None:
                numeric_results = (
                    self.numeric_cell_recognizer.recognize_rows(
                        image=image,
                        rows=rows,
                        headers=recognition.lines,
                    )
                )

            bill = self.bill_extractor.extract_from_table(
                text=recognition.full_text,
                rows=rows,
                numeric_results=numeric_results,
            )

            recognized_text = recognition.full_text

        validation = self.bill_validator.validate(bill)

        return BillProcessingResponse(
            recognized_text=recognized_text,
            bill=bill,
            validation=validation,
        )
