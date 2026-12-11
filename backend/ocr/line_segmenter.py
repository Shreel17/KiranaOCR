
"""Text-line segmentation for preprocessed bill images."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TextLine:
    """A detected text line and its position in the source image."""

    image: np.ndarray
    x: int
    y: int
    width: int
    height: int


class LineSegmenter:
    """Detect and extract horizontal text lines."""

    def __init__(
        self,
        min_line_height: int = 8,
        min_line_width: int = 15,
        vertical_gap: int = 5,
        padding: int = 8,
    ) -> None:
        if min_line_height < 1 or min_line_width < 1:
            raise ValueError("Minimum dimensions must be positive")

        if vertical_gap < 0 or padding < 0:
            raise ValueError("Gap and padding cannot be negative")

        self.min_line_height = min_line_height
        self.min_line_width = min_line_width
        self.vertical_gap = vertical_gap
        self.padding = padding

    def segment(self, image: np.ndarray) -> list[TextLine]:
        """Detect text regions and return vertically ordered line crops."""

        if not isinstance(image, np.ndarray):
            raise TypeError("Expected a NumPy image array")

        if image.size == 0:
            raise ValueError("Input image must not be empty")

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image.copy()
        else:
            raise ValueError("Expected a grayscale or BGR image")

        height, width = gray.shape

        # Convert dark handwriting into foreground pixels.
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            15,
        )

        # Join nearby characters belonging to the same text line.
        kernel_width = max(15, min(width // 30, 60))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_width, 3),
        )

        connected = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )

        contours, _ = cv2.findContours(
            connected,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        boxes = []

        for contour in contours:
            x, y, box_width, box_height = cv2.boundingRect(contour)

            if (
                box_height < self.min_line_height
                or box_width < self.min_line_width
            ):
                continue

            boxes.append((x, y, box_width, box_height))

        # Merge vertically overlapping or closely spaced regions.
        boxes.sort(key=lambda box: box[1])

        merged: list[list[int]] = []

        for x, y, box_width, box_height in boxes:
            if not merged:
                merged.append([x, y, x + box_width, y + box_height])
                continue

            previous = merged[-1]

            if y <= previous[3] + self.vertical_gap:
                previous[0] = min(previous[0], x)
                previous[1] = min(previous[1], y)
                previous[2] = max(previous[2], x + box_width)
                previous[3] = max(previous[3], y + box_height)
            else:
                merged.append([x, y, x + box_width, y + box_height])

        lines = []

        for x1, y1, x2, y2 in merged:
            left = max(0, x1 - self.padding)
            top = max(0, y1 - self.padding)
            right = min(width, x2 + self.padding)
            bottom = min(height, y2 + self.padding)

            crop = gray[top:bottom, left:right]

            if crop.size == 0:
                continue

            lines.append(
                TextLine(
                    image=crop,
                    x=left,
                    y=top,
                    width=right - left,
                    height=bottom - top,
                )
            )

        return lines
