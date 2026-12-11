
"""Calculate image crops for numeric table cells."""

from __future__ import annotations

from dataclasses import dataclass

from backend.ocr.table_reconstructor import ReconstructedRow
from backend.ocr.paddle_engine import PaddleRecognizedText


@dataclass(frozen=True)
class NumericCrop:
    """Coordinates of a numeric cell in the original image."""

    column: str
    box: tuple[int, int, int, int]


class NumericCropper:
    """Build numeric crops using detected table column positions."""

    def __init__(
        self,
        horizontal_padding: int = 12,
        vertical_padding: int = 8,
    ) -> None:
        if horizontal_padding < 0 or vertical_padding < 0:
            raise ValueError("Crop padding cannot be negative")

        self.horizontal_padding = horizontal_padding
        self.vertical_padding = vertical_padding

    def create_crop(
        self,
        column: str,
        center_x: float,
        center_y: float,
        column_width: int,
        row_height: int,
        image_size: tuple[int, int],
    ) -> NumericCrop:
        """Calculate a bounded crop around a numeric table cell."""

        image_width, image_height = image_size

        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive")

        if column_width <= 0 or row_height <= 0:
            raise ValueError("Cell dimensions must be positive")

        half_width = column_width / 2
        half_height = row_height / 2

        x1 = max(
            0,
            int(center_x - half_width - self.horizontal_padding),
        )
        y1 = max(
            0,
            int(center_y - half_height - self.vertical_padding),
        )
        x2 = min(
            image_width,
            int(center_x + half_width + self.horizontal_padding),
        )
        y2 = min(
            image_height,
            int(center_y + half_height + self.vertical_padding),
        )

        if x1 >= x2 or y1 >= y2:
            raise ValueError("Calculated crop is empty")

        return NumericCrop(
            column=column,
            box=(x1, y1, x2, y2),
        )


    def create_row_crops(
        self,
        row: ReconstructedRow,
        headers: list[PaddleRecognizedText],
        image_size: tuple[int, int],
        column_width: int = 150,
        row_height: int = 60,
    ) -> list[NumericCrop]:
        """Create numeric crops using header and row geometry."""

        if row.row_type not in {"item", "total"}:
            return []

        header_centers = {}

        aliases = {
        "rate": {"rate", "price"},
        "amount": {"amount"},
       }

        for header in headers:
            normalized = header.text.strip().lower()

            for column, names in aliases.items():
                if normalized in names:
                    header_centers[column] = (
                        header.x + header.width / 2
                    )

        crops = []

        for column in ("rate", "amount"):
            if column not in header_centers:
                continue

            cell = row.cells.get(column)

            if cell is None:
                continue

            center_y = cell.y + cell.height / 2

            crop = self.create_crop(
                column=column,
                center_x=header_centers[column],
                center_y=center_y,
                column_width=column_width,
                row_height=row_height,
                image_size=image_size,
            )

            crops.append(crop)

        return crops
