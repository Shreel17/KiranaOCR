import numpy as np
import pytest
from PIL import Image

from backend.ocr.preprocessing import ImagePreprocessor


def test_load_image_returns_bgr():
    image = Image.new("RGB", (200, 100), "white")

    result = ImagePreprocessor.load_image(image)

    assert result.shape == (100, 200, 3)
    assert result.dtype == np.uint8


def test_resize_preserves_small_image():
    image = np.zeros((100, 200, 3), dtype=np.uint8)

    result = ImagePreprocessor.resize(image, max_dimension=2400)

    assert result.shape == image.shape


def test_resize_limits_large_image():
    image = np.zeros((2000, 3000, 3), dtype=np.uint8)

    result = ImagePreprocessor.resize(image, max_dimension=1200)

    assert max(result.shape[:2]) == 1200
    assert result.shape[1] == 1200


def test_deskew_preserves_dimensions():
    image = np.full((400, 600, 3), 255, dtype=np.uint8)

    result = ImagePreprocessor.deskew(image)

    assert result.shape == image.shape


def test_enhance_contrast_returns_three_channels():
    image = np.full((300, 400, 3), 255, dtype=np.uint8)

    result = ImagePreprocessor.enhance_contrast(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_preprocess_returns_valid_image():
    image = Image.new("RGB", (800, 600), "white")

    result = ImagePreprocessor.preprocess(image)

    assert isinstance(result, np.ndarray)
    assert result.shape == (600, 800, 3)
    assert np.isfinite(result).all()


def test_resize_rejects_invalid_dimension():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        ImagePreprocessor.resize(image, max_dimension=0)