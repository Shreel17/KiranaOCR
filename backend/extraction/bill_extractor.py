"""Extract structured bill information from OCR text."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from backend.ocr.numeric_cell_recognizer import NumericCellResult
from backend.ocr.table_reconstructor import ReconstructedRow
from backend.schemas.bill import (
    BillData,
    BillItem,
    NumericOCRCandidate,
)


class BillExtractor:
    """Parse recognized bill text into structured bill data."""

    DATE_REGEX = re.compile(
        r"(?<!\w)(?:"
        r"\d{1,2}\s+[A-Za-z]+\s+\d{4}"
        r"|\d{1,2}[-/]\d{1,2}[-/]\d{4}"
        r"|\d{4}-\d{2}-\d{2}"
        r")(?!\w)"
    )

    ITEM_PATTERN = re.compile(
        r"^(?P<name>[A-Za-z][A-Za-z\s-]*?)\s+"
        r"(?P<quantity>\d+(?:\.\d+)?)\s+"
        r"(?P<unit>kg|g|gram|grams|litre|liter|l|ml|"
        r"pack|pkt|packet|packets|pcs|piece|pieces)\s+"
        r"(?:Rs\.?|INR|₹)?\s*"
        r"(?P<price>\d+(?:\.\d{1,2})?)$",
        re.IGNORECASE,
    )

    TABLE_ITEM_PATTERN = re.compile(
        r"^(?P<name>[A-Za-z][A-Za-z\s-]*?)\s+"
        r"(?P<quantity>\d+(?:\.\d+)?)\s+"
        r"(?P<unit>kg|g|gram|grams|litre|liter|l|ml|"
        r"pack|pkt|packet|packets|pcs|piece|pieces)\s+"
        r"(?:Rs\.?|INR|₹)?\s*"
        r"(?P<rate>\d+(?:\.\d{1,2})?)\s+"
        r"(?:Rs\.?|INR|₹)?\s*"
        r"(?P<amount>\d+(?:\.\d{1,2})?)$",
        re.IGNORECASE,
    )

    AMOUNT_PATTERN = (
        r"(?:Rs\.?|INR|₹|£|E)?\s*"
        r"(?P<amount>\d+(?:\.\d{1,2})?)"
    )

    TOTAL_PATTERN = re.compile(
        rf"^(?:(?:grand\s+)?total|amount\s+payable)\s*[:\-]?\s*"
        rf"{AMOUNT_PATTERN}$",
        re.IGNORECASE,
    )

    SUBTOTAL_PATTERN = re.compile(
        rf"^sub\s*total\s*[:\-]?\s*"
        rf"{AMOUNT_PATTERN}$",
        re.IGNORECASE,
    )

    def extract(self, text: str) -> BillData:
        """Extract known fields from OCR text."""

        if not isinstance(text, str):
            raise TypeError("OCR text must be a string")

        lines = [
            re.sub(
                r"\s+[-–—]\s+",
                " ",
                re.sub(r"^\s*\d+\s*[.)]\s*", "", line),
            ).strip()
            for line in text.splitlines()
            if line.strip()
        ]

        shop_name = next(
            (
                line
                for line in lines
                if (
                    len(line) >= 8
                    and len(re.findall(r"[A-Za-z]", line)) >= 5
                    and (
                        line.isupper()
                        or re.search(
                            r"\b(store|stores|shop|mart|provision)\b",
                            line,
                            re.IGNORECASE,
                        )
                    )
                )
            ),
            lines[0] if lines else None,
        )
        bill_date = None
        customer_name = None
        items = []
        subtotal = None
        total = None

        for line in lines:
            if bill_date is None:
                bill_date = self._extract_date(line)

            if customer_name is None:
                customer_match = re.match(
                    r"^customer\s*[:\-]?\s*(.+)$",
                    line,
                    re.IGNORECASE,
                )
                if customer_match:
                    customer_name = customer_match.group(1).strip()

            total_match = self.TOTAL_PATTERN.fullmatch(line)

            if total_match:
                total = self._to_decimal(
                    total_match.group("amount")
                )
                continue

            subtotal_match = self.SUBTOTAL_PATTERN.fullmatch(line)

            if subtotal_match:
                subtotal = self._to_decimal(
                    subtotal_match.group("amount")
                )
                continue

            table_match = self.TABLE_ITEM_PATTERN.fullmatch(line)

            if table_match:
                items.append(
                    BillItem(
                        name=table_match.group("name").strip(),
                        quantity=self._to_decimal(
                            table_match.group("quantity")
                        ),
                        unit=table_match.group("unit").lower(),
                        rate=self._to_decimal(
                            table_match.group("rate")
                        ),
                        amount=self._to_decimal(
                            table_match.group("amount")
                        ),
                    )
                )
                continue

            item_match = self.ITEM_PATTERN.fullmatch(line)

            if item_match:
                items.append(
                    BillItem(
                        name=item_match.group("name").strip(),
                        quantity=self._to_decimal(
                            item_match.group("quantity")
                        ),
                        unit=item_match.group("unit").lower(),
                        price=self._to_decimal(
                            item_match.group("price")
                        ),
                    )
                )

        return BillData(
            shop_name=shop_name,
            bill_date=bill_date,
            customer_name=customer_name,
            items=items,
            subtotal=subtotal,
            total=total,
            currency="INR",
        )

    def extract_from_table(
        self,
        text: str,
        rows: list[ReconstructedRow],
        numeric_results: list[NumericCellResult] | None = None,
    ) -> BillData:
        """Extract table data while preserving competing OCR readings."""

        if not isinstance(text, str):
            raise TypeError("OCR text must be a string")

        results = numeric_results or []

        numeric_lookup = {
            (result.row_index, result.column): result
            for result in results
        }

        bill = self.extract(text)

        table_items: list[BillItem] = []
        table_total = None
        selected_values: dict[tuple[int, str], Decimal | None] = {}

        for row_index, row in enumerate(rows):
            item_name = row.get("item")

            if not item_name:
                continue

            if row.row_type == "total":
                result = numeric_lookup.get((row_index, "amount"))

                if result is not None:
                    table_total = self._resolve_numeric_value(
                        focused_value=result.recognized_text,
                        original_value=result.original_text,
                    )
                    selected_values[(row_index, "amount")] = table_total

                continue

            if row.row_type != "item":
                continue

            quantity_text = row.get("quantity") or ""

            # Correct common OCR confusion: Ipack -> 1pack.
            quantity_text = re.sub(
                r"^[Il](?=\s*(?:pack|pkt|packet|packets|pcs|piece|pieces)\b)",
                "1",
                quantity_text.strip(),
                flags=re.IGNORECASE,
            )

            quantity_match = re.fullmatch(
                r"\s*(\d+(?:\.\d+)?)\s*"
                r"(kg|g|gram|grams|litre|liter|l|ml|"
                r"pack|packs|pkt|pkts|packet|packets|pcs|piece|pieces)?\s*",
                quantity_text,
                re.IGNORECASE,
            )

            quantity = None
            unit = None

            if quantity_match:
                quantity = self._to_decimal(quantity_match.group(1))
                unit = quantity_match.group(2)

            rate_result = numeric_lookup.get((row_index, "rate"))
            amount_result = numeric_lookup.get((row_index, "amount"))

            rate = self._resolve_numeric_value(
                focused_value=(
                    rate_result.recognized_text
                    if rate_result is not None else None
                ),
                original_value=row.get("rate"),
            )

            amount = self._resolve_numeric_value(
                focused_value=(
                    amount_result.recognized_text
                    if amount_result is not None else None
                ),
                original_value=row.get("amount"),
            )

            selected_values[(row_index, "rate")] = rate
            selected_values[(row_index, "amount")] = amount

            table_items.append(
                BillItem(
                    name=item_name.strip(),
                    quantity=quantity,
                    unit=unit.lower() if unit else None,
                    rate=rate,
                    amount=amount,
                )
            )

        if table_items:
            bill.items = table_items

        if table_total is not None:
            bill.total = table_total

        candidates: list[NumericOCRCandidate] = []

        for result in results:
            row = (
                rows[result.row_index]
                if 0 <= result.row_index < len(rows)
                else None
            )

            if row is None:
                continue

            if result.column not in {"rate", "amount"}:
                continue

            field = (
                "total"
                if row.row_type == "total"
                else result.column
            )

            original_value = self._to_decimal(
                self._extract_numeric_value(result.original_text)
            )
            focused_value = self._to_decimal(
                self._extract_numeric_value(result.recognized_text)
            )

            conflict = (
                original_value is not None
                and focused_value is not None
                and original_value != focused_value
            )

            candidates.append(
                NumericOCRCandidate(
                    row_index=result.row_index,
                    item_name=(
                        result.item_name
                        or row.get("item")
                    ),
                    field=field,
                    original_text=result.original_text,
                    focused_text=result.recognized_text,
                    selected_value=selected_values.get(
                        (result.row_index, result.column)
                    ),
                    conflict=conflict,
                )
            )

        bill.numeric_ocr_candidates = candidates

        return bill


    @classmethod
    def _resolve_numeric_value(
        cls,
        focused_value: str | None,
        original_value: str | None,
    ) -> Decimal | None:
        """Prefer valid focused OCR, retaining the original as fallback."""
        focused = cls._to_decimal(
            cls._extract_numeric_value(focused_value)
        )
        if focused is not None:
            return focused
        return cls._to_decimal(
            cls._extract_numeric_value(original_value)
        )

    @staticmethod
    def _extract_numeric_value(value: str | None) -> str | None:
        """Extract a numeric value without guessing missing digits."""

        if not value:
            return None

        cleaned = re.sub(r"[\s,]", "", value)

        match = re.fullmatch(
            r"(?:Rs\.?|INR|₹|£|E)?(\d+(?:\.\d{1,2})?)",
            cleaned,
            re.IGNORECASE,
        )

        return match.group(1) if match else None

    @classmethod
    def _extract_date(cls, text: str) -> date | None:
        """Find and parse supported bill dates.

        Numeric dates use the Indian DD/MM/YYYY convention.
        Compact dates must contain exactly eight digits.
        """

        # Recover slash separators misread as "1" in labelled dates.
        # Example: Date:1011212026 -> 10/12/2026.
        labelled_match = re.search(
            r"\bdate\s*[:\-]?\s*(\d{2})1(\d{2})1(\d{4})(?!\d)",
            text,
            re.IGNORECASE,
        )

        if labelled_match:
            day, month, year = labelled_match.groups()
            try:
                return datetime.strptime(
                    f"{day}/{month}/{year}",
                    "%d/%m/%Y",
                ).date()
            except ValueError:
                pass

        # Parse compact DDMMYYYY dates only when explicitly labelled.
        compact_match = re.search(
            r"\bdate\s*[:\-]?\s*(\d{8})(?!\d)",
            text,
            re.IGNORECASE,
        )

        if compact_match:
            try:
                return datetime.strptime(
                    compact_match.group(1),
                    "%d%m%Y",
                ).date()
            except ValueError:
                pass

        match = cls.DATE_REGEX.search(text)

        if not match:
            return None

        value = match.group().strip()

        formats = (
            "%d %B %Y",
            "%d %b %Y",
            "%d-%m-%Y",
            "%d/%m/%Y",
            "%Y-%m-%d",
            "%d%m%Y",
        )

        for date_format in formats:
            try:
                return datetime.strptime(
                    value,
                    date_format,
                ).date()
            except ValueError:
                continue

        return None

    @staticmethod
    def _to_decimal(value: str | None) -> Decimal | None:
        """Convert a numeric string into Decimal safely."""

        if value is None:
            return None

        try:
            return Decimal(value)
        except (InvalidOperation, TypeError):
            return None
