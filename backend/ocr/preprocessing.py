
"""Image preprocessing utilities for handwritten bill OCR."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


class ImagePreprocessor:
    """Normalize bill images before text-line segmentation."""

    @staticmethod
    def load_image(image: Image.Image) -> np.ndarray:
        """Convert a PIL image into an OpenCV BGR image."""

        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image")

        rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def resize(
        image: np.ndarray,
        max_dimension: int = 2400,
    ) -> np.ndarray:
        """Resize large images while preserving their aspect ratio."""

        if max_dimension <= 0:
            raise ValueError("max_dimension must be positive")

        height, width = image.shape[:2]
        largest = max(height, width)

        if largest <= max_dimension:
            return image.copy()

        scale = max_dimension / largest

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def correct_orientation(image: np.ndarray) -> np.ndarray:
        """Apply EXIF orientation during loading and preserve image shape."""

        # PIL handles EXIF orientation when opening images with
        # ImageOps.exif_transpose. This method is intentionally a
        # no-op until orientation detection is implemented separately.
        return image.copy()

    @staticmethod
    def enhance_contrast(image: np.ndarray) -> np.ndarray:
        """Improve local contrast without aggressively sharpening ink."""

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        enhanced = clahe.apply(gray)

        return cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2BGR,
        )



    @staticmethod
    def deskew(
        image: np.ndarray,
        max_skew_degrees: float = 15.0,
    ) -> np.ndarray:
        """Correct small document rotations using foreground pixels."""

        if not 0 < max_skew_degrees <= 45:
            raise ValueError("max_skew_degrees must be between 0 and 45")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        coordinates = cv2.findNonZero(binary)

        if coordinates is None or len(coordinates) < 10:
            return image.copy()

        raw_angle = cv2.minAreaRect(coordinates)[-1]

        # Normalize OpenCV's rectangle angle into a small skew angle.
        if raw_angle < -45:
           angle = 90 + raw_angle
        else:
            angle = raw_angle

        if abs(angle) > max_skew_degrees or abs(angle) < 0.15:
            return image.copy()

        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0,
        )

        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )


    @classmethod
    def preprocess(
        cls,
        image: Image.Image,
        max_dimension: int = 2400,
    ) -> np.ndarray:
        """Run the default preprocessing pipeline."""

        result = cls.load_image(image)
        result = cls.correct_orientation(result)
        result = cls.resize(result, max_dimension)
        result = cls.deskew(result)
        result = cls.enhance_contrast(result)

        return result
