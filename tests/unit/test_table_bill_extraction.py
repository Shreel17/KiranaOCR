from decimal import Decimal

from backend.extraction.bill_extractor import BillExtractor
from backend.ocr.numeric_cell_recognizer import NumericCellResult
from backend.ocr.paddle_engine import PaddleRecognizedText
from backend.ocr.table_reconstructor import (
    ReconstructedCell,
    ReconstructedRow,
    TableReconstructor,
)


def make_regions():
    data = [
        ("Item", 100, 20),
        ("Qty", 400, 20),
        ("Rate", 650, 20),
        ("Amount", 950, 20),
        ("Rice", 100, 80),
        ("2kg", 400, 80),
        ("£60", 650, 80),
        ("2120", 950, 80),
        ("Sugar", 100, 140),
        ("1kg", 400, 140),
        ("£45", 650, 140),
        ("£45", 950, 140),
        ("Total", 100, 220),
        ("E315", 950, 220),
    ]

    return [
        PaddleRecognizedText(
            text=text,
            confidence=0.98,
            x=x,
            y=y,
            width=60,
            height=25,
        )
        for text, x, y in data
    ]


def test_extracts_reconstructed_table():
    rows = TableReconstructor().reconstruct(make_regions())

    bill = BillExtractor().extract_from_table(
        text=(
            "SHREE GENERAL STORE\n"
            "Date 08/12/2026\n"
        ),
        rows=rows,
    )

    assert len(bill.items) == 2

    assert bill.items[0].name == "Rice"
    assert bill.items[0].quantity == Decimal("2")
    assert bill.items[0].unit == "kg"
    assert bill.items[0].rate == Decimal("60")
    assert bill.items[0].amount == Decimal("2120")

    assert bill.items[1].name == "Sugar"
    assert bill.items[1].quantity == Decimal("1")
    assert bill.items[1].unit == "kg"
    assert bill.items[1].rate == Decimal("45")
    assert bill.items[1].amount == Decimal("45")

    assert bill.total is None


def test_focused_numeric_results_override_original_values():
    rows = TableReconstructor().reconstruct(make_regions())

    numeric_results = [
        NumericCellResult(
            row_index=0,
            item_name="Rice",
            column="rate",
            original_text="£60",
            recognized_text="60",
            crop_box=(600, 70, 800, 110),
        ),
        NumericCellResult(
            row_index=0,
            item_name="Rice",
            column="amount",
            original_text="2120",
            recognized_text="120",
            crop_box=(900, 70, 1100, 110),
        ),
        NumericCellResult(
            row_index=1,
            item_name="Sugar",
            column="rate",
            original_text="£45",
            recognized_text="45",
            crop_box=(600, 130, 800, 170),
        ),
        NumericCellResult(
            row_index=1,
            item_name="Sugar",
            column="amount",
            original_text="£45",
            recognized_text="45",
            crop_box=(900, 130, 1100, 170),
        ),
        NumericCellResult(
            row_index=2,
            item_name="Total",
            column="amount",
            original_text="E315",
            recognized_text="315",
            crop_box=(900, 210, 1100, 250),
        ),
    ]

    bill = BillExtractor().extract_from_table(
        text="SHREE GENERAL STORE",
        rows=rows,
        numeric_results=numeric_results,
    )

    assert bill.items[0].rate == Decimal("60")
    assert bill.items[0].amount == Decimal("120")
    assert bill.items[0].price == Decimal("120")

    assert bill.items[1].rate == Decimal("45")
    assert bill.items[1].amount == Decimal("45")

    assert bill.total == Decimal("315")

    # Preserve original and focused OCR readings for later review.
    rice_amount = next(
        candidate
        for candidate in bill.numeric_ocr_candidates
        if candidate.row_index == 0 and candidate.field == "amount"
    )
    assert rice_amount.original_text == "2120"
    assert rice_amount.focused_text == "120"
    assert rice_amount.selected_value == Decimal("120")
    assert rice_amount.conflict is True

    total_candidate = next(
        candidate
        for candidate in bill.numeric_ocr_candidates
        if candidate.row_index == 2 and candidate.field == "total"
    )
    assert total_candidate.selected_value == Decimal("315")


def test_unreadable_focused_result_falls_back_to_original_value():
    rows = [
        ReconstructedRow(
            cells={
                "item": ReconstructedCell(
                    "Rice", 0.98, "item", 100, 80, 60, 25
                ),
                "quantity": ReconstructedCell(
                    "2kg", 0.98, "quantity", 400, 80, 60, 25
                ),
                "rate": ReconstructedCell(
                    "60", 0.98, "rate", 650, 80, 60, 25
                ),
                "amount": ReconstructedCell(
                    "120", 0.98, "amount", 950, 80, 60, 25
                ),
            },
            row_type="item",
        )
    ]
    numeric_results = [
        NumericCellResult(
            row_index=0,
            item_name="Rice",
            column="amount",
            original_text="120",
            recognized_text="unreadable",
            crop_box=(900, 70, 1100, 110),
        )
    ]
    bill = BillExtractor().extract_from_table(
        text="SHREE GENERAL STORE\n",
        rows=rows,
        numeric_results=numeric_results,
    )

    assert bill.items[0].rate == Decimal("60")
    assert bill.items[0].amount == Decimal("120")

def test_table_quantity_recognizes_ocr_one_and_pack_units():
    rows = [
        ReconstructedRow(
            cells={
                "item": ReconstructedCell("Tea", 0.98, "item", 100, 80, 60, 25),
                "quantity": ReconstructedCell("Ipack", 0.90, "quantity", 400, 80, 60, 25),
                "rate": ReconstructedCell("85", 0.98, "rate", 650, 80, 60, 25),
                "amount": ReconstructedCell("85", 0.98, "amount", 950, 80, 60, 25),
            },
            row_type="item",
        ),
        ReconstructedRow(
            cells={
                "item": ReconstructedCell("Soap", 0.98, "item", 100, 140, 60, 25),
                "quantity": ReconstructedCell("2pkt", 0.90, "quantity", 400, 140, 60, 25),
                "rate": ReconstructedCell("30", 0.98, "rate", 650, 140, 60, 25),
                "amount": ReconstructedCell("60", 0.98, "amount", 950, 140, 60, 25),
            },
            row_type="item",
        ),
    ]

    bill = BillExtractor().extract_from_table(
        text="SHIV GENERAL STORE",
        rows=rows,
    )

    assert bill.items[0].quantity == Decimal("1")
    assert bill.items[0].unit == "pack"
    assert bill.items[1].quantity == Decimal("2")
    assert bill.items[1].unit == "pkt"
