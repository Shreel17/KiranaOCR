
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
