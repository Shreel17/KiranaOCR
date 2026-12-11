from decimal import Decimal

from backend.schemas.bill import BillData, BillItem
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

    assert result.is_valid is True
    assert any(
        issue.code == "TOTAL_MISSING"
        for issue in result.issues
    )


def test_missing_item_price_skips_total_comparison():
    bill = BillData(
        items=[
            BillItem(name="Milk", price=60),
            BillItem(name="Sugar"),
        ],
        total=110,
    )

    result = BillValidator().validate(bill)

    assert result.is_valid is True
    assert not any(
        issue.code == "TOTAL_MISMATCH"
        for issue in result.issues
    )


def test_empty_bill():
    bill = BillData()

    result = BillValidator().validate(bill)

    assert any(
        issue.code == "NO_ITEMS"
        for issue in result.issues
    )

    assert any(
        issue.code == "TOTAL_MISSING"
        for issue in result.issues
    )