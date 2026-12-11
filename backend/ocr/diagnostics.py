"""Generate visual diagnostics for OCR preprocessing."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.ocr.preprocessing import ImagePreprocessor


def generate_diagnostic(
    image_path: str,
    output_path: str,
) -> None:
    """Save original and preprocessed images side by side."""

    original = Image.open(image_path).convert("RGB")

    original_array = np.asarray(original)

    loaded = ImagePreprocessor.load_image(original)
    resized = ImagePreprocessor.resize(loaded)
    deskewed = ImagePreprocessor.deskew(resized)
    enhanced = ImagePreprocessor.enhance_contrast(deskewed)

    original_bgr = cv2.cvtColor(
        original_array,
        cv2.COLOR_RGB2BGR,
    )

    panels = [
        ("Original", original_bgr),
        ("Deskewed", deskewed),
        ("Enhanced", enhanced),
    ]

    height, width = panels[0][1].shape[:2]
    resized_panels = []

    for title, panel in panels:
        panel = cv2.resize(
            panel,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )

        cv2.putText(
            panel,
            title,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
        )

        resized_panels.append(panel)

    comparison = np.hstack(resized_panels)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(destination), comparison):
        raise RuntimeError("Could not save diagnostic image")

    print(f"Diagnostic image saved: {destination}")


if __name__ == "__main__":
    generate_diagnostic(
        "sample_bills/images/synthetic_bill_001.png",
        "storage/processed/synthetic_bill_001_diagnostic.png",
    )