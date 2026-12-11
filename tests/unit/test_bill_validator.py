from decimal import Decimal

from backend.schemas.bill import (
    BillData,
    BillItem,
    NumericOCRCandidate,
)
from backend.validation.bill_validator import BillValidator


def test_valid_bill_total():
    bill = BillData(
        items=[
            BillItem(name="Milk", quantity=2, unit="litre", price=60),
            BillItem(name="Sugar", quantity=1, unit="kg", price=50),
        ],
        total=110,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert result.issues == ()


def test_total_mismatch():
    bill = BillData(
        items=[
            BillItem(name="Milk", price=60),
            BillItem(name="Sugar", price=50),
        ],
        total=120,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "TOTAL_MISMATCH"
        for issue in result.issues
    )


def test_missing_total():
    bill = BillData(
        items=[
            BillItem(name="Milk", price=60),
        ]
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "TOTAL_MISSING"
        for issue in result.issues
    )


def test_missing_item_price_requires_review():
    bill = BillData(
        items=[
            BillItem(name="Milk", price=60),
            BillItem(name="Sugar"),
        ],
        total=110,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "ITEM_AMOUNT_MISSING"
        for issue in result.issues
    )
    assert not any(
        issue.code == "TOTAL_MISMATCH"
        for issue in result.issues
    )


def test_empty_bill():
    bill = BillData()

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "NO_ITEMS"
        for issue in result.issues
    )
    assert any(
        issue.code == "TOTAL_MISSING"
        for issue in result.issues
    )


def test_missing_quantity_requires_review_but_does_not_invalidate():
    bill = BillData(
        items=[
            BillItem(name="Milk", quantity=2, price=70),
            BillItem(name="Oil", price=150),
        ],
        total=220,
        subtotal=220,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert any(
        issue.code == "ITEM_QUANTITY_MISSING"
        and issue.severity == "warning"
        for issue in result.issues
    )


def test_subtotal_mismatch():
    bill = BillData(
        items=[
            BillItem(name="Milk", quantity=2, amount=70),
            BillItem(name="Rice", quantity=1, amount=100),
        ],
        subtotal=180,
        total=180,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "SUBTOTAL_MISMATCH"
        for issue in result.issues
    )


def test_correct_subtotal_and_total():
    bill = BillData(
        items=[
            BillItem(name="Milk", quantity=2, amount=70),
            BillItem(name="Rice", quantity=1, amount=100),
        ],
        subtotal=170,
        total=170,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert result.issues == ()


def test_item_calculation_mismatch():
    bill = BillData(
        items=[
            BillItem(
                name="Sugar",
                quantity=2,
                unit="kg",
                rate=481,
                amount=96,
            ),
            BillItem(
                name="Oil",
                quantity=1,
                unit="L",
                rate=160,
                amount=160,
            ),
            BillItem(
                name="Salt",
                quantity=2,
                unit="pkt",
                rate=18,
                amount=36,
            ),
        ],
        subtotal=292,
        total=292,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "ITEM_CALCULATION_MISMATCH"
        and issue.severity == "error"
        for issue in result.issues
    )


def test_valid_bill_with_tax_added_to_subtotal():
    bill = BillData(
        items=[
            BillItem(name="Rice", quantity=1, amount=100),
        ],
        subtotal=100,
        tax=5,
        tax_inclusive=False,
        total=105,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert result.issues == ()


def test_valid_bill_with_tax_and_no_explicit_subtotal():
    bill = BillData(
        items=[
            BillItem(name="Rice", quantity=1, amount=100),
            BillItem(name="Sugar", quantity=1, amount=50),
        ],
        tax=7.5,
        tax_inclusive=False,
        total=157.5,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert result.issues == ()


def test_tax_inclusive_total_mismatch_is_detected():
    bill = BillData(
        items=[
            BillItem(name="Rice", amount=100),
        ],
        subtotal=100,
        tax=5,
        tax_inclusive=True,
        total=110,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is False
    assert any(
        issue.code == "TOTAL_MISMATCH"
        and issue.severity == "error"
        for issue in result.issues
    )

def test_unknown_tax_treatment_requires_review():
    bill = BillData(
        items=[
            BillItem(name="Rice", quantity=1, amount=100),
        ],
        subtotal=100,
        tax=5,
        total=105,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert any(
        issue.code == "TAX_TREATMENT_UNKNOWN"
        and issue.severity == "warning"
        for issue in result.issues
    )


def test_numeric_ocr_conflict_generates_warning_without_invalidating_bill():
    bill = BillData(
        items=[
            BillItem(
                name="Rice",
                quantity=1,
                unit="kg",
                rate=120,
                amount=120,
            ),
        ],
        subtotal=120,
        total=120,
        numeric_ocr_candidates=[
            NumericOCRCandidate(
                row_index=0,
                item_name="Rice",
                field="amount",
                original_text="2120",
                focused_text="120",
                selected_value=Decimal("120"),
                conflict=True,
            )
        ],
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True

    conflict_issues = [
        issue
        for issue in result.issues
        if issue.code == "OCR_NUMERIC_CONFLICT"
    ]

    assert len(conflict_issues) == 1
    assert conflict_issues[0].severity == "warning"
    assert "Rice" in conflict_issues[0].message
    assert "2120" in conflict_issues[0].message
    assert "120" in conflict_issues[0].message


def test_matching_numeric_ocr_readings_do_not_generate_conflict_warning():
    bill = BillData(
        items=[
            BillItem(name="Rice", quantity=1, amount=120),
        ],
        total=120,
        numeric_ocr_candidates=[
            NumericOCRCandidate(
                row_index=0,
                item_name="Rice",
                field="amount",
                original_text="120",
                focused_text="120",
                selected_value=Decimal("120"),
                conflict=False,
            )
        ],
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert not any(
        issue.code == "OCR_NUMERIC_CONFLICT"
        for issue in result.issues
    )
