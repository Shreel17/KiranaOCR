from types import SimpleNamespace

from PIL import Image

from backend.services.bill_processing_service import (
    BillProcessingService,
)
from backend.ocr.numeric_cell_recognizer import NumericCellResult
from backend.ocr.paddle_engine import PaddleRecognizedText
from backend.ocr.table_reconstructor import (
    ReconstructedCell,
    ReconstructedRow,
)


class FakeRecognitionService:
    """Provide predictable OCR output without loading TrOCR."""

    def recognize_bill(self, image):
        return SimpleNamespace(
            full_text=(
                "Shree General Store\n"
                "Date 10 December 2026\n"
                "Milk 2 litre Rs 60\n"
                "Sugar 1 kg Rs 50\n"
                "Total Rs 110"
            )
        )


def test_complete_bill_processing():
    service = BillProcessingService(
        recognition_service=FakeRecognitionService()
    )

    image = Image.new("RGB", (800, 600), "white")

    result = service.process(image)

    assert result.bill.shop_name == "Shree General Store"
    assert len(result.bill.items) == 2
    assert result.bill.total == 110
    assert result.validation.is_valid is True
    assert result.validation.issues == ()


def test_ambiguous_total_requires_review():
    class AmbiguousRecognitionService:
        def recognize_bill(self, image):
            return SimpleNamespace(
                full_text=(
                    "Shree General Store\n"
                    "Milk 2 litre Rs 60\n"
                    "Sugar 1 kg Rs 50\n"
                    "Total Rs 1 10"
                )
            )

    service = BillProcessingService(
        recognition_service=AmbiguousRecognitionService()
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert result.bill.total is None
    assert any(
        issue.code == "TOTAL_MISSING"
        for issue in result.validation.issues
    )


def make_table_rows():
    """Create a small reconstructed bill table for integration tests."""

    item_row = ReconstructedRow(
        cells={
            "item": ReconstructedCell(
                "Milk", 0.98, "item", 100, 100, 80, 30
            ),
            "quantity": ReconstructedCell(
                "2 litre", 0.98, "quantity", 300, 100, 80, 30
            ),
            "rate": ReconstructedCell(
                "30", 0.98, "rate", 500, 100, 80, 30
            ),
            "amount": ReconstructedCell(
                "60", 0.98, "amount", 700, 100, 80, 30
            ),
        },
        row_type="item",
    )

    total_row = ReconstructedRow(
        cells={
            "item": ReconstructedCell(
                "Total", 0.98, "item", 100, 160, 80, 30
            ),
            "amount": ReconstructedCell(
                "60", 0.98, "amount", 700, 160, 80, 30
            ),
        },
        row_type="total",
    )

    return [item_row, total_row]


class FakePaddleEngine:
    def recognize_bill(self, image):
        return SimpleNamespace(
            full_text=(
                "Shree General Store\n"
                "Date 10 December 2026\n"
                "Milk 2 litre\n"
                "Total"
            ),
            lines=[
                PaddleRecognizedText(
                    text="Item",
                    confidence=0.98,
                    x=100,
                    y=50,
                    width=80,
                    height=30,
                )
            ],
        )


class FakeTableReconstructor:
    def reconstruct(self, lines):
        assert len(lines) == 1
        return make_table_rows()


class FakeNumericCellRecognizer:
    def recognize_rows(self, image, rows, headers):
        assert len(rows) == 2

        return [
            NumericCellResult(
                row_index=0,
                item_name="Milk",
                column="rate",
                original_text="30",
                recognized_text="30",
                crop_box=(480, 90, 580, 140),
            ),
            NumericCellResult(
                row_index=0,
                item_name="Milk",
                column="amount",
                original_text="60",
                recognized_text="60",
                crop_box=(680, 90, 780, 140),
            ),
            NumericCellResult(
                row_index=1,
                item_name="Total",
                column="amount",
                original_text="60",
                recognized_text="60",
                crop_box=(680, 150, 780, 200),
            ),
        ]


def test_paddle_table_processing_completes_successfully():
    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
        table_reconstructor=FakeTableReconstructor(),
        numeric_cell_recognizer=FakeNumericCellRecognizer(),
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert result.bill.shop_name == "Shree General Store"
    assert len(result.bill.items) == 1
    assert result.bill.items[0].name == "Milk"
    assert result.bill.items[0].rate == 30
    assert result.bill.items[0].amount == 60
    assert result.bill.total == 60
    assert result.validation.is_valid is True


def test_paddle_processing_without_numeric_recognizer_uses_original_values():
    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
        table_reconstructor=FakeTableReconstructor(),
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert len(result.bill.items) == 1
    assert result.bill.items[0].name == "Milk"
    assert result.bill.items[0].rate == 30
    assert result.bill.items[0].amount == 60
    assert result.bill.total is None
    assert result.validation.is_valid is False
    assert any(
    issue.code == "TOTAL_MISSING"
    for issue in result.validation.issues
)

def test_processing_rejects_non_image_input():
    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
    )

    try:
        service.process("not an image")
        assert False, "Expected TypeError"
    except TypeError as error:
        assert "PIL Image" in str(error)


from backend.ocr.ollama_engine import OllamaOCRError
from backend.schemas.bill import BillData, BillItem


class FakeOllamaEngine:
    def recognize_bill(self, image):
        return BillData(
            shop_name="OM STORES",
            customer_name="Raj",
            items=[
                BillItem(
                    name="Oil",
                    quantity=1,
                    unit="L",
                    rate=160,
                    amount=160,
                )
            ],
            total=160,
        )


class FailingOllamaEngine:
    def recognize_bill(self, image):
        raise OllamaOCRError("Ollama unavailable")


def test_ollama_structured_result_is_preferred():
    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
        table_reconstructor=FakeTableReconstructor(),
        numeric_cell_recognizer=FakeNumericCellRecognizer(),
        ollama_engine=FakeOllamaEngine(),
    )
    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert result.bill.shop_name == "OM STORES"
    assert result.bill.customer_name == "Raj"
    assert result.bill.items[0].name == "Oil"
    assert result.bill.items[0].amount == 160
    assert result.bill.total == 160

    # Paddle numeric OCR evidence must survive Ollama preference.
    assert len(result.bill.numeric_ocr_candidates) == 3
    assert {
        candidate.field
        for candidate in result.bill.numeric_ocr_candidates
    } == {"rate", "amount", "total"}

    # Readable OCR text still comes from PaddleOCR.
    assert "Shree General Store" in result.recognized_text



def test_ollama_failure_falls_back_to_paddle():
    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
        table_reconstructor=FakeTableReconstructor(),
        numeric_cell_recognizer=FakeNumericCellRecognizer(),
        ollama_engine=FailingOllamaEngine(),
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert result.bill.shop_name == "Shree General Store"
    assert result.bill.items[0].name == "Milk"
    assert result.bill.items[0].amount == 60
    assert result.bill.total == 60
    assert result.validation.is_valid is True
def test_ollama_empty_items_fall_back_to_paddle_items():
    class EmptyItemsOllamaEngine:
        def recognize_bill(self, image):
            return BillData(
                shop_name="OM STORES",
                customer_name="Raj",
                items=[],
                total=160,
            )

    service = BillProcessingService(
        paddle_engine=FakePaddleEngine(),
        table_reconstructor=FakeTableReconstructor(),
        numeric_cell_recognizer=FakeNumericCellRecognizer(),
        ollama_engine=EmptyItemsOllamaEngine(),
    )

    image = Image.new("RGB", (800, 600), "white")
    result = service.process(image)

    assert result.bill.shop_name == "OM STORES"
    assert result.bill.customer_name == "Raj"
    assert len(result.bill.items) == 1
    assert result.bill.items[0].name == "Milk"
    assert result.bill.items[0].amount == 60
    assert result.bill.total == 160
