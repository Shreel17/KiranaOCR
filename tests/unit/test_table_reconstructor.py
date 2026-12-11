from backend.ocr.paddle_engine import PaddleRecognizedText
from backend.ocr.table_reconstructor import TableReconstructor


def region(text, x, y, width=80, height=30, confidence=0.99):
    return PaddleRecognizedText(
        text=text,
        confidence=confidence,
        x=x,
        y=y,
        width=width,
        height=height,
    )


def test_reconstructs_table_rows_and_columns():
    regions = [
        region("Item", 100, 100),
        region("Qty", 350, 100),
        region("Rate", 600, 100),
        region("Amount", 850, 100, width=100),

        region("Rice", 100, 150),
        region("2kg", 350, 150),
        region("60", 600, 150),
        region("120", 850, 150),

        region("Sugar", 100, 200),
        region("1kg", 350, 200),
        region("45", 600, 200),
        region("45", 850, 200),
    ]

    rows = TableReconstructor().reconstruct(regions)

    assert len(rows) == 2

    assert rows[0].get("item") == "Rice"
    assert rows[0].get("quantity") == "2kg"
    assert rows[0].get("rate") == "60"
    assert rows[0].get("amount") == "120"

    assert rows[1].get("item") == "Sugar"
    assert rows[1].get("amount") == "45"


def test_returns_empty_when_no_header_is_detected():
    regions = [
        region("Rice", 100, 100),
        region("2kg", 350, 100),
        region("60", 600, 100),
    ]

    assert TableReconstructor().reconstruct(regions) == []


def test_empty_input_returns_empty_rows():
    assert TableReconstructor().reconstruct([]) == []


def test_rejects_invalid_row_tolerance():
    import pytest

    with pytest.raises(ValueError):
        TableReconstructor(row_tolerance=0)


def test_classifies_item_and_total_rows():
    regions = [
        region("Item", 100, 100),
        region("Qty", 350, 100),
        region("Rate", 600, 100),
        region("Amount", 850, 100, width=100),

        region("Rice", 100, 150),
        region("2kg", 350, 150),
        region("60", 600, 150),
        region("120", 850, 150),

        region("Total", 100, 220),
        region("315", 850, 220),
    ]

    rows = TableReconstructor().reconstruct(regions)

    assert len(rows) == 2
    assert rows[0].row_type == "item"
    assert rows[0].get("item") == "Rice"
    assert rows[1].row_type == "total"
    assert rows[1].get("amount") == "315"


def test_classifies_total_label_with_amount_as_total():
    regions = [
        region("Item", 100, 100),
        region("Qty", 350, 100),
        region("Rate", 600, 100),
        region("Amount", 850, 100, width=100),
        region("Rice", 100, 150),
        region("2kg", 350, 150),
        region("60", 600, 150),
        region("120", 850, 150),
        region("Total:375", 100, 220),
    ]

    rows = TableReconstructor().reconstruct(regions)

    assert len(rows) == 2
    assert rows[0].row_type == "item"
    assert rows[1].row_type == "total"
    assert rows[1].get("item") == "Total:375"