
"""End-to-end bill processing orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image

from backend.extraction.bill_extractor import BillExtractor
from backend.ocr.numeric_cell_recognizer import NumericCellRecognizer
from backend.ocr.ollama_engine import OllamaOCREngine, OllamaOCRError
from backend.ocr.paddle_engine import PaddleOCREngine
from backend.ocr.table_reconstructor import TableReconstructor
from backend.schemas.bill import BillData
from backend.validation.bill_validator import (
    BillValidator,
    ValidationResult,
)

if TYPE_CHECKING:
    from backend.ocr.recognition_service import RecognitionService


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
        ollama_engine: OllamaOCREngine | None = None,
    ) -> None:
        self.paddle_engine = paddle_engine
        self.recognition_service = recognition_service
        self.ollama_engine = ollama_engine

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

    def _process_existing_ocr(
        self,
        image: Image.Image,
    ) -> tuple[str, BillData]:
        """Run the existing TrOCR or PaddleOCR processing path."""

        if self.paddle_engine is None:
            recognition = self.recognition_service.recognize_bill(image)
            recognized_text = recognition.full_text
            bill = self.bill_extractor.extract(recognized_text)
            return recognized_text, bill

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

        return recognition.full_text, bill

    def process(self, image: Image.Image) -> BillProcessingResponse:
        """Process a bill, preferring Ollama when configured."""

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        # Keep the existing OCR result as readable text and as fallback.
        recognized_text, fallback_bill = self._process_existing_ocr(
            image
        )

        bill = fallback_bill

        if self.ollama_engine is not None:
            try:
                bill = self.ollama_engine.recognize_bill(image)

                # Preserve numeric evidence from the existing OCR path
                # while keeping Ollama's structured fields preferred.
                bill = bill.model_copy(
                    update={
                        # Use Paddle table items only when Ollama
                        # could not extract any items.
                        "items": bill.items or fallback_bill.items,
                        "numeric_ocr_candidates": [
                            *bill.numeric_ocr_candidates,
                            *fallback_bill.numeric_ocr_candidates,
                        ],
                    }
                )

            except OllamaOCRError:
                # Preserve the existing OCR workflow if Ollama fails.
                bill = fallback_bill

        validation = self.bill_validator.validate(bill)

        return BillProcessingResponse(
            recognized_text=recognized_text,
            bill=bill,
            validation=validation,
        )
