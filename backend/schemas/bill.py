"""Validated data models for extracted kirana bills."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NumericOCRCandidate(BaseModel):
    """Preserve competing OCR readings for a numeric bill field."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    item_name: Optional[str] = Field(default=None, max_length=200)
    field: str = Field(pattern=r"^(rate|amount|total)$")
    original_text: str
    focused_text: str
    selected_value: Optional[Decimal] = Field(default=None, ge=0)
    conflict: bool

class BillItem(BaseModel):
    """A single item extracted from a bill."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)

    quantity: Optional[Decimal] = Field(
        default=None,
        gt=0,
    )

    unit: Optional[str] = Field(
        default=None,
        max_length=30,
    )

    # Legacy field: represents the total item price.
    price: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )

    # New table-aware fields.
    rate: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )

    amount: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )

    @model_validator(mode="after")
    def synchronize_legacy_price(self):
        """Keep legacy price compatible with item amount."""

        if self.amount is None and self.price is not None:
            self.amount = self.price

        if self.price is None and self.amount is not None:
            self.price = self.amount

        return self


class BillData(BaseModel):
    """Structured information extracted from a bill."""

    model_config = ConfigDict(extra="forbid")

    shop_name: Optional[str] = Field(
        default=None,
        max_length=200,
    )

    customer_name: Optional[str] = Field(
        default=None,
        max_length=200,
    )

    bill_date: Optional[date] = None

    items: list[BillItem] = Field(default_factory=list)

    subtotal: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )

    tax: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )
    tax_inclusive: Optional[bool] = None

    total: Optional[Decimal] = Field(
        default=None,
        ge=0,
    )

    currency: str = Field(
        default="INR",
        min_length=3,
        max_length=3,
    )

    numeric_ocr_candidates: list[NumericOCRCandidate] = Field(
        default_factory=list
    )
