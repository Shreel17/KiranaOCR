"""Financial and consistency validation for extracted bills."""

from dataclasses import dataclass
from decimal import Decimal

from backend.schemas.bill import BillData


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    issues: tuple[ValidationIssue, ...]


class BillValidator:
    """Validate extracted bill amounts and financial consistency."""

    def validate(self, bill: BillData) -> ValidationResult:
        issues: list[ValidationIssue] = []

        for candidate in bill.numeric_ocr_candidates:
            if not candidate.conflict:
                continue

            location = (
                f"row {candidate.row_index + 1}"
                + (
                    f" ({candidate.item_name})"
                    if candidate.item_name
                    else ""
                )
            )

            issues.append(
                ValidationIssue(
                    code="OCR_NUMERIC_CONFLICT",
                    message=(
                        f"Conflicting OCR readings for "
                        f"{candidate.field} at {location}: "
                        f"original='{candidate.original_text}', "
                        f"focused='{candidate.focused_text}', "
                        f"selected={candidate.selected_value}. "
                        "Please verify this value against the bill image."
                    ),
                    severity="warning",
                )
            )

        if not bill.items:
            issues.append(
                ValidationIssue(
                    code="NO_ITEMS",
                    message="No bill items were extracted.",
                    severity="error",
                )
            )

        if any(item.quantity is None for item in bill.items):
            issues.append(
                ValidationIssue(
                    code="ITEM_QUANTITY_MISSING",
                    message=(
                        "One or more item quantities could not be "
                        "reliably extracted. Please review the bill."
                    ),
                    severity="warning",
                )
            )

        for item in bill.items:
            if (
                item.quantity is not None
                and item.rate is not None
                and item.amount is not None
            ):
                calculated_amount = item.quantity * item.rate

                if calculated_amount != item.amount:
                    issues.append(
                        ValidationIssue(
                            code="ITEM_CALCULATION_MISMATCH",
                            message=(
                                f"{item.name}: quantity multiplied by rate "
                                f"equals {calculated_amount}, but extracted "
                                f"amount is {item.amount}. Please review."
                            ),
                            severity="error",
                        )
                    )

        item_amounts = [
            item.amount if item.amount is not None else item.price
            for item in bill.items
        ]

        has_missing_amounts = any(
            amount is None for amount in item_amounts
        )

        if has_missing_amounts:
            issues.append(
                ValidationIssue(
                    code="ITEM_AMOUNT_MISSING",
                    message=(
                        "One or more item amounts could not be "
                        "reliably extracted."
                    ),
                    severity="error",
                )
            )

        item_total = sum(
            (amount for amount in item_amounts if amount is not None),
            Decimal("0"),
        )

        amounts_complete = bool(bill.items) and not has_missing_amounts

        if (
            bill.subtotal is not None
            and amounts_complete
            and item_total != bill.subtotal
        ):
            issues.append(
                ValidationIssue(
                    code="SUBTOTAL_MISMATCH",
                    message=(
                        f"Item amounts sum to {item_total}, "
                        f"but bill subtotal is {bill.subtotal}."
                    ),
                    severity="error",
                )
            )

        if bill.total is None:
            issues.append(
                ValidationIssue(
                    code="TOTAL_MISSING",
                    message="Bill total could not be reliably extracted.",
                    severity="error",
                )
            )
        elif amounts_complete:
            base_amount = (
                bill.subtotal
                if bill.subtotal is not None
                else item_total
            )
            if bill.tax is None or bill.tax_inclusive is True:
                expected_total = base_amount
            elif bill.tax_inclusive is False:
                expected_total = base_amount + bill.tax
            else:
                issues.append(
                    ValidationIssue(
                        code="TAX_TREATMENT_UNKNOWN",
                        message=(
                            "Tax was extracted, but it is unclear "
                            "whether it is included in the bill total. "
                            "Please review."
                        ),
                        severity="warning",
                    )
                )
                expected_total = None

            if (
                expected_total is not None
                and expected_total != bill.total
            ):
                issues.append(
                    ValidationIssue(
                        code="TOTAL_MISMATCH",
                        message=(
                            f"Expected bill total is {expected_total} "
                            f"(base {base_amount}, tax {bill.tax}, "
                            f"tax_inclusive={bill.tax_inclusive}), "
                            f"but extracted total is {bill.total}."
                        ),
                        severity="error",
                    )
                )

        return ValidationResult(
            is_valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )
