"""Common interface for all OCR engines.

Every OCR engine must accept a single text-line image and return
a structured recognition result.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from PIL import Image


@dataclass(frozen=True)
class OcrResult:
    """Normalized output returned by an OCR engine."""

    text: str
    confidence: Optional[float]
    engine: str
    language: str


class OcrEngine(ABC):
    """Abstract interface for interchangeable OCR engines."""

    @abstractmethod
    def recognize(self, image: Image.Image) -> OcrResult:
        """Recognize text from one cropped text-line image."""
        raise NotImplementedError
