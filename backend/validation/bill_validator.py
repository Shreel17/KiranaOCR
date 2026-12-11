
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

        item_amounts = [
            item.amount if item.amount is not None else item.price
            for item in bill.items
        ]

        has_missing_amounts = any(
            amount is None for amount in item_amounts
        )

        item_total = sum(
            (
                amount
                for amount in item_amounts
                if amount is not None
            ),
            Decimal("0"),
        )

        if bill.total is not None and not has_missing_amounts:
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

        if bill.total is None:
            issues.append(
                ValidationIssue(
                    code="TOTAL_MISSING",
                    message="Bill total could not be reliably extracted.",
                    severity="warning",
                )
            )

        if not bill.items:
            issues.append(
                ValidationIssue(
                    code="NO_ITEMS",
                    message="No bill items were extracted.",
                    severity="warning",
                )
            )

        return ValidationResult(
            is_valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )
