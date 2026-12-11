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

def test_detects_headers_with_case_punctuation_and_alias_variations():
    regions = [
        region("Item Name", 100, 100),
        region("QTY.", 350, 100),
        region("Price", 600, 100),
        region("Amt", 850, 100),

        region("Rice", 100, 150),
        region("2kg", 350, 150),
        region("60", 600, 150),
        region("120", 850, 150),
    ]

    rows = TableReconstructor().reconstruct(regions)

    assert len(rows) == 1
    assert rows[0].get("item") == "Rice"
    assert rows[0].get("quantity") == "2kg"
    assert rows[0].get("rate") == "60"
    assert rows[0].get("amount") == "120"


def test_detects_headers_with_extra_whitespace():
    regions = [
        region("  ITEM  ", 100, 100),
        region(" Quantity ", 350, 100),
        region(" RATE ", 600, 100),
        region(" AMOUNT ", 850, 100),

        region("Wheat", 100, 150),
        region("5kg", 350, 150),
        region("40", 600, 150),
        region("200", 850, 150),
    ]

    rows = TableReconstructor().reconstruct(regions)

    assert len(rows) == 1
    assert rows[0].get("item") == "Wheat"
    assert rows[0].get("amount") == "200"


def test_assigns_cells_using_midpoints_between_column_centers():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    group = [
        region("Rice", 180, 150, width=80),
        region("2kg", 300, 150, width=80),
        region("60", 550, 150, width=80),
        region("120", 800, 150, width=80),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells["item"].text == "Rice"
    assert cells["quantity"].text == "2kg"
    assert cells["rate"].text == "60"
    assert cells["amount"].text == "120"


def test_does_not_assign_distant_region_to_unrelated_column():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    group = [
        region("FooterText", 1400, 150, width=80),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells == {}


def test_merges_multiple_regions_in_same_column_and_preserves_geometry():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    group = [
        region("Rice", 70, 150, width=60),
        region("12", 570, 150, width=30),
        region("0", 610, 150, width=20),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells["item"].text == "Rice"
    assert cells["rate"].text == "12 0"
    assert cells["rate"].confidence is None
    assert cells["rate"].x == 570
    assert cells["rate"].y == 150
    assert cells["rate"].width == 60
    assert cells["rate"].height == 30


def test_handles_duplicate_column_centers_without_crashing():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 350.0,
        "amount": 850.0,
    }

    group = [
        region("Rice", 70, 150, width=60),
        region("120", 820, 150, width=60),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells["item"].text == "Rice"
    assert cells["amount"].text == "120"


def test_reconstruct_ignores_zero_sized_regions():
    reconstructor = TableReconstructor()

    regions = [
        region("Item", 70, 100, width=60, height=30),
        region("Qty", 300, 100, width=50, height=30),
        region("Rice", 70, 200, width=0, height=30),
        region("2kg", 300, 200, width=50, height=0),
    ]

    rows = reconstructor.reconstruct(regions)

    assert rows == []


def test_does_not_assign_full_width_region_to_a_single_column():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    group = [
        region("Grand Total 375", 50, 200, width=900, height=30),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells == {}


def test_ignores_columns_with_duplicate_header_centers():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 350.0,
        "amount": 850.0,
    }

    group = [
        region("Rice", 70, 150, width=60),
        region("120", 820, 150, width=60),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert "item" in cells
    assert "amount" in cells
    assert "quantity" not in cells
    assert "rate" not in cells


def test_does_not_assign_text_to_ambiguous_duplicate_center_columns():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 350.0,
        "amount": 850.0,
    }

    group = [
        region("Rice", 70, 150, width=60),
        region("5kg", 320, 150, width=60),
        region("120", 820, 150, width=60),
    ]

    cells = reconstructor._assign_cells(group, columns)

    assert cells["item"].text == "Rice"
    assert "quantity" not in cells
    assert "rate" not in cells
    assert cells["amount"].text == "120"


def test_assigns_region_slightly_left_of_first_column_center():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    cells = reconstructor._assign_cells(
        [region("Rice", -10, 150, width=20)],
        columns,
    )

    assert cells["item"].text == "Rice"


def test_assigns_region_slightly_right_of_last_column_center():
    reconstructor = TableReconstructor()

    columns = {
        "item": 100.0,
        "quantity": 350.0,
        "rate": 600.0,
        "amount": 850.0,
    }

    cells = reconstructor._assign_cells(
        [region("120", 940, 150, width=20)],
        columns,
    )

    assert cells["amount"].text == "120"
