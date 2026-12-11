from datetime import date
from decimal import Decimal

from backend.extraction.bill_extractor import BillExtractor


def test_extract_shop_name():
    bill = BillExtractor().extract(
        "Shree General Store\nMilk 2 litre Rs 60"
    )

    assert bill.shop_name == "Shree General Store"


def test_extract_date():
    bill = BillExtractor().extract(
        "Shree General Store\nDate 10 December 2026"
    )

    assert bill.bill_date == date(2026, 12, 10)


def test_extract_items():
    bill = BillExtractor().extract(
        "Shree General Store\n"
        "Milk 2 litre Rs 60\n"
        "Sugar 1 kg Rs 50"
    )

    assert len(bill.items) == 2

    assert bill.items[0].name == "Milk"
    assert bill.items[0].quantity == Decimal("2")
    assert bill.items[0].unit == "litre"
    assert bill.items[0].price == Decimal("60")

    assert bill.items[1].name == "Sugar"
    assert bill.items[1].price == Decimal("50")


def test_extract_total():
    bill = BillExtractor().extract(
        "Shree General Store\nTotal Rs 110"
    )

    assert bill.total == Decimal("110")


def test_extract_grand_total():
    bill = BillExtractor().extract(
        "Shree General Store\nGrand Total: Rs. 250.50"
    )

    assert bill.total == Decimal("250.50")


def test_reject_ambiguous_ocr_total():
    bill = BillExtractor().extract(
        "Shree General Store\nTotal Rs 1 10"
    )

    assert bill.total is None


def test_extract_subtotal():
    bill = BillExtractor().extract(
        "Shree General Store\nSubtotal Rs 100"
    )

    assert bill.subtotal == Decimal("100")


def test_empty_bill():
    bill = BillExtractor().extract("")

    assert bill.shop_name is None
    assert bill.bill_date is None
    assert bill.items == []
    assert bill.total is None


def test_extract_table_format_items():
    text = """
    Shree General Store
    10 December 2026
    Rice 2 kg 60 120
    Sugar 1 kg 75 75
    Oil 1 litre 120 120
    Total Rs 315
    """

    bill = BillExtractor().extract(text)

    assert len(bill.items) == 3

    assert bill.items[0].name == "Rice"
    assert bill.items[0].quantity == Decimal("2")
    assert bill.items[0].rate == Decimal("60")
    assert bill.items[0].amount == Decimal("120")

    assert bill.items[1].name == "Sugar"
    assert bill.items[1].amount == Decimal("75")

    assert bill.items[2].name == "Oil"
    assert bill.items[2].amount == Decimal("120")

    assert bill.total == Decimal("315")


def test_extract_total_without_currency_symbol():
    bill = BillExtractor().extract(
        "SHIV GENERAL STORE\nTotal:375"
    )

    assert bill.total == Decimal("375")
    assert bill.items == []


def test_extract_amount_payable():
    bill = BillExtractor().extract(
        "OM STORES\nAmount Payable: 292"
    )

    assert bill.total == Decimal("292")


def test_extract_numbered_freeform_items():
    bill = BillExtractor().extract(
        "OM STORES\n"
        "Customer: Raj\n"
        "1. Sugar - 2 kg - 48 - 96\n"
        "2. Oil - 1 L - 160 - 160\n"
        "3. Salt - 2 pkt - 18 - 36\n"
        "Amount Payable: 292"
    )

    assert len(bill.items) == 3
    assert bill.items[0].name == "Sugar"
    assert bill.items[0].quantity == Decimal("2")
    assert bill.items[0].rate == Decimal("48")
    assert bill.items[0].amount == Decimal("96")
    assert bill.items[1].name == "Oil"
    assert bill.items[2].name == "Salt"
    assert bill.total == Decimal("292")


def test_total_line_is_not_extracted_as_item():
    bill = BillExtractor().extract(
        "SHIV GENERAL STORE\n"
        "Wheat 5 kg 40 200\n"
        "Tea 1 pack 85 85\n"
        "Total:375"
    )

    assert len(bill.items) == 2
    assert bill.total == Decimal("375")

def test_extract_fused_handwritten_bill_lines():
    text = (
        "OM STORES\n"
        "Customer:Raj\n"
        "1.Sugar-2kg-E481kg-296\n"
        "20i1-1L-Z1601L-Z160\n"
        "3Salt-2pkt-E18lpkt-236\n"
        "Amount Payable: £292"
    )

    bill = BillExtractor().extract(text)

    assert bill.shop_name == "OM STORES"
    assert bill.customer_name == "Raj"
    assert bill.total == Decimal("292")


def test_extract_numeric_indian_date():
    bill = BillExtractor().extract("SHIV GENERAL STORE\nDate: 10/11/2026")

    assert bill.bill_date == date(2026, 11, 10)


def test_extract_compact_indian_date():
    bill = BillExtractor().extract("SHIV GENERAL STORE\nDate: 10112026")

    assert bill.bill_date == date(2026, 11, 10)


def test_reject_invalid_compact_date():
    bill = BillExtractor().extract("SHIV GENERAL STORE\nDate: 32132026")

    assert bill.bill_date is None


def test_extract_recovered_labelled_ten_digit_ocr_date():
    bill = BillExtractor().extract(
        "SHIV GENERAL STORE\nDate: 1011212026"
    )

    assert bill.bill_date == date(2026, 12, 10)


def test_reject_unlabelled_ten_digit_reference():
    bill = BillExtractor().extract(
        "SHIV GENERAL STORE\nReference: 1011212026"
    )

    assert bill.bill_date is None
