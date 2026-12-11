
import pytest

from backend.ocr.numeric_cropper import NumericCropper


def test_calculates_numeric_crop_coordinates():
    cropper = NumericCropper(
        horizontal_padding=12,
        vertical_padding=8,
    )

    crop = cropper.create_crop(
        column="amount",
        center_x=960,
        center_y=490,
        column_width=120,
        row_height=60,
        image_size=(1200, 1600),
    )

    assert crop.column == "amount"
    assert crop.box == (888, 452, 1032, 528)


def test_crop_is_clamped_to_image_boundaries():
    cropper = NumericCropper()

    crop = cropper.create_crop(
        column="rate",
        center_x=10,
        center_y=10,
        column_width=100,
        row_height=50,
        image_size=(1200, 1600),
    )

    assert crop.box[0] == 0
    assert crop.box[1] == 0


def test_rejects_invalid_image_dimensions():
    cropper = NumericCropper()

    with pytest.raises(ValueError):
        cropper.create_crop(
            column="amount",
            center_x=100,
            center_y=100,
            column_width=100,
            row_height=50,
            image_size=(0, 1600),
        )


def test_rejects_invalid_cell_dimensions():
    cropper = NumericCropper()

    with pytest.raises(ValueError):
        cropper.create_crop(
            column="amount",
            center_x=100,
            center_y=100,
            column_width=0,
            row_height=50,
            image_size=(1200, 1600),
        )


def test_rejects_negative_padding():
    with pytest.raises(ValueError):
        NumericCropper(horizontal_padding=-1)
from backend.ocr.numeric_cropper import NumericCropper
from backend.ocr.table_reconstructor import ReconstructedCell, ReconstructedRow
from backend.ocr.paddle_engine import PaddleRecognizedText


def test_row_crops_use_actual_numeric_cell_geometry():
    cropper = NumericCropper(
        horizontal_padding=12,
        vertical_padding=8,
    )

    headers = [
        PaddleRecognizedText("Rate", 0.99, 600, 100, 80, 30),
        PaddleRecognizedText("Amount", 0.99, 900, 100, 100, 30),
    ]

    row = ReconstructedRow(
        cells={
            "rate": ReconstructedCell(
                "40", 0.95, "rate", 650, 300, 40, 20
            ),
            "amount": ReconstructedCell(
                "200", 0.95, "amount", 820, 300, 60, 20
            ),
        },
        row_type="item",
    )

    crops = cropper.create_row_crops(
        row=row,
        headers=headers,
        image_size=(1200, 1600),
    )

    assert [(crop.column, crop.box) for crop in crops] == [
        ("rate", (638, 292, 702, 328)),
        ("amount", (808, 292, 892, 328)),
    ]
