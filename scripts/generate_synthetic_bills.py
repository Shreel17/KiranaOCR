
"""Generate reproducible synthetic English kirana bills.

These samples are intended for OCR development and benchmarking.
They are computer-font renderings, not genuine handwriting.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "sample_bills" / "images"
GROUND_TRUTH_DIR = ROOT / "sample_bills" / "ground_truth"

CANVAS_SIZE = (1200, 800)
BACKGROUND = "white"
INK = (25, 25, 25)

FONT_DIR = Path("C:/Windows/Fonts")

SAMPLES = [
    {
        "id": "002",
        "font": "PRISTINA.TTF",
        "shop": "Patel Grocery Store",
        "date": "11 December 2026",
        "items": [
            ("Rice", "2 kg", "80"),
            ("Oil", "1 litre", "120"),
        ],
        "total": "200",
    },
    {
        "id": "003",
        "font": "MISTRAL.TTF",
        "shop": "Shree Krishna Stores",
        "date": "12 December 2026",
        "items": [
            ("Tea", "1 packet", "75"),
            ("Sugar", "2 kg", "100"),
        ],
        "total": "175",
    },
    {
        "id": "004",
        "font": "BRUSHSCI.TTF",
        "shop": "Modern Kirana Shop",
        "date": "13 December 2026",
        "items": [
            ("Wheat", "5 kg", "250"),
            ("Salt", "1 kg", "20"),
        ],
        "total": "270",
    },
    {
        "id": "005",
        "font": "comic.ttf",
        "shop": "Ganesh General Store",
        "date": "14 December 2026",
        "items": [
            ("Milk", "2 litre", "60"),
            ("Bread", "1 packet", "40"),
        ],
        "total": "100",
    },
    {
        "id": "006",
        "font": "LHANDW.TTF",
        "shop": "Ambika Provision Store",
        "date": "15 December 2026",
        "items": [
            ("Dal", "1 kg", "110"),
            ("Rice", "1 kg", "65"),
        ],
        "total": "175",
    },
]


def create_bill(sample: dict) -> tuple[Image.Image, list[str]]:
    """Render one synthetic bill and return its expected text lines."""

    font_path = FONT_DIR / sample["font"]

    shop_font = ImageFont.truetype(str(font_path), 48)
    body_font = ImageFont.truetype(str(font_path), 38)

    image = Image.new("RGB", CANVAS_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)

    lines = [
        sample["shop"],
        f"Date {sample['date']}",
    ]

    for item_name, quantity, price in sample["items"]:
        lines.append(f"{item_name} {quantity} Rs {price}")

    lines.append(f"Total Rs {sample['total']}")

    y_positions = [100, 210, 320, 430, 540]

    for index, text in enumerate(lines):
        font = shop_font if index == 0 else body_font

        draw.text(
            (95, y_positions[index]),
            text,
            font=font,
            fill=INK,
        )

    return image, lines


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    for sample in SAMPLES:
        image_name = f"synthetic_bill_{sample['id']}.png"
        image_path = IMAGE_DIR / image_name

        image, expected_lines = create_bill(sample)
        image.save(image_path, format="PNG")

        ground_truth = {
            "image": image_name,
            "language": "en",
            "font": sample["font"],
            "expected_text": "\n".join(expected_lines),
            "expected_lines": expected_lines,
        }

        ground_truth_path = (
            GROUND_TRUTH_DIR
            / f"synthetic_bill_{sample['id']}.json"
        )

        ground_truth_path.write_text(
            json.dumps(
                ground_truth,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(f"Generated: {image_path.name}")
        print(f"Ground truth: {ground_truth_path.name}")


if __name__ == "__main__":
    main()
