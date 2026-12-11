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
    """Validate extracted bill amounts and consistency."""

    def validate(self, bill: BillData) -> ValidationResult:
        issues: list[ValidationIssue] = []

        if not bill.items:
            issues.append(
                ValidationIssue(
                    code="NO_ITEMS",
                    message="No bill items were extracted.",
                    severity="error",
                )
            )

        # Missing quantities need manual review, but do not
        # automatically invalidate an otherwise complete bill.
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

        # Check whether quantity multiplied by rate matches item amount.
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
                                f"{item.name}: quantity × rate equals "
                                f"{calculated_amount}, but extracted amount "
                                f"is {item.amount}. Please review."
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
            (
                amount
                for amount in item_amounts
                if amount is not None
            ),
            Decimal("0"),
        )

        # Compare item amounts with the stated subtotal when available.
        if (
            bill.subtotal is not None
            and bill.items
            and not has_missing_amounts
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
        elif bill.items and not has_missing_amounts:
            if item_total != bill.total:
                issues.append(
                    ValidationIssue(
                        code="TOTAL_MISMATCH",
                        message=(
                            f"Item amounts sum to {item_total}, "
                            f"but bill total is {bill.total}."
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