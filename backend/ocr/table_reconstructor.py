"""Reconstruct structured rows from PaddleOCR text regions."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from backend.ocr.paddle_engine import PaddleRecognizedText


@dataclass(frozen=True)
class ReconstructedCell:
    """A text region assigned to a table column."""

    text: str
    confidence: float | None
    column: str
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class ReconstructedRow:
    """Cells belonging to one approximate horizontal row."""

    cells: dict[str, ReconstructedCell]
    row_type: str = "other"

    def get(self, column: str) -> str | None:
        cell = self.cells.get(column)
        return cell.text if cell else None


class TableReconstructor:
    """Group OCR regions into rows and infer table columns."""

    COLUMN_NAMES = {
        "item": ("item", "description", "product", "particulars"),
        "quantity": ("qty", "quantity"),
        "rate": ("rate", "price"),
        "amount": ("amount", "total"),
    }

    TOTAL_LABELS = {
        "total",
        "grand total",
        "bill total",
        "net total",
    }

    def __init__(self, row_tolerance: float = 0.65) -> None:
        if not 0 < row_tolerance <= 1:
            raise ValueError("row_tolerance must be between 0 and 1")

        self.row_tolerance = row_tolerance

    def reconstruct(
        self,
        regions: list[PaddleRecognizedText],
    ) -> list[ReconstructedRow]:
        """Group regions into rows and assign detected table columns."""

        if not regions:
            return []

        valid_regions = [
            region
            for region in regions
            if region.text.strip() and region.width >= 0 and region.height >= 0
        ]

        if not valid_regions:
            return []

        groups = self._group_rows(valid_regions)

        header_index = self._find_header_row(groups)

        if header_index is None:
            return []

        headers = groups[header_index]
        columns = self._detect_columns(headers)

        if not columns:
            return []

        reconstructed: list[ReconstructedRow] = []

        for group_index, group in enumerate(groups):
            if group_index <= header_index:
                continue

            cells = self._assign_cells(group, columns)

            if cells:
                reconstructed.append(
                    ReconstructedRow(
                        cells=cells,
                        row_type=self._classify_row(cells),
                    )
                )

        return reconstructed

    @classmethod
    def _classify_row(
        cls,
        cells: dict[str, ReconstructedCell],
    ) -> str:
        """Classify reconstructed item and total rows."""

        item_text = cells.get("item")
        if item_text is None:
            return "other"

        normalized = " ".join(item_text.text.strip().lower().split())
        for label in cls.TOTAL_LABELS:
            if normalized == label or normalized.startswith(f"{label}:"):
                return "total"

        return "item"

    def _group_rows(
        self,
        regions: list[PaddleRecognizedText],
    ) -> list[list[PaddleRecognizedText]]:
        """Group regions using vertical center positions."""

        ordered = sorted(
            regions,
            key=lambda region: (
                region.y + region.height / 2,
                region.x,
            ),
        )

        groups: list[list[PaddleRecognizedText]] = []

        for region in ordered:
            center_y = region.y + region.height / 2

            best_group = None
            best_distance = float("inf")

            for group in groups:
                group_center = median(
                    item.y + item.height / 2 for item in group
                )

                typical_height = median(
                    max(item.height, 1) for item in group
                )

                tolerance = max(
                    8,
                    typical_height * self.row_tolerance,
                )

                distance = abs(center_y - group_center)

                if distance <= tolerance and distance < best_distance:
                    best_group = group
                    best_distance = distance

            if best_group is None:
                groups.append([region])
            else:
                best_group.append(region)

        for group in groups:
            group.sort(key=lambda region: region.x)

        return sorted(
            groups,
            key=lambda group: median(
                item.y + item.height / 2 for item in group
            ),
        )

    def _find_header_row(
        self,
        groups: list[list[PaddleRecognizedText]],
    ) -> int | None:
        """Find the row containing recognizable table headers."""

        for index, group in enumerate(groups):
            texts = [region.text.strip().lower() for region in group]

            matches = 0

            for aliases in self.COLUMN_NAMES.values():
                if any(text in aliases for text in texts):
                    matches += 1

            if matches >= 2:
                return index

        return None

    def _detect_columns(
        self,
        header: list[PaddleRecognizedText],
    ) -> dict[str, float]:
        """Use header positions to estimate column centers."""

        columns: dict[str, float] = {}

        for region in header:
            text = region.text.strip().lower()
            center_x = region.x + region.width / 2

            for column, aliases in self.COLUMN_NAMES.items():
                if text in aliases:
                    columns[column] = center_x
                    break

        return columns

    def _assign_cells(
        self,
        group: list[PaddleRecognizedText],
        columns: dict[str, float],
    ) -> dict[str, ReconstructedCell]:
        """Assign regions to columns, ignoring full-width text."""

        cells: dict[str, ReconstructedCell] = {}

        centers = sorted(columns.values())
        gaps = [
            right - left
            for left, right in zip(centers, centers[1:])
        ]

        max_region_width = (
            median(gaps) * 1.5 if gaps else float("inf")
        )

        for region in group:
            # Ignore footer text spanning multiple columns.
            if region.width > max_region_width:
                continue

            center_x = region.x + region.width / 2

            column = min(
                columns,
                key=lambda name: abs(center_x - columns[name]),
            )

            if column in cells:
                previous = cells[column]
                combined_text = (previous.text + " " + region.text).strip()
                merged_x = min(previous.x, region.x)
                merged_y = min(previous.y, region.y)

                cells[column] = ReconstructedCell(
                    text=combined_text,
                    confidence=None,
                    column=column,
                    x=merged_x,
                    y=merged_y,
                    width=max(
                        previous.x + previous.width,
                        region.x + region.width,
                    )
                    - merged_x,
                    height=max(
                        previous.y + previous.height,
                        region.y + region.height,
                    )
                    - merged_y,
                )
            else:
                cells[column] = ReconstructedCell(
                    text=region.text,
                    confidence=region.confidence,
                    column=column,
                    x=region.x,
                    y=region.y,
                    width=region.width,
                    height=region.height,
                )

        return cells