
"""Run OCR evaluation across the complete synthetic bill dataset."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

from backend.ocr.evaluation import (
    calculate_cer,
    calculate_wer,
    evaluate_lines,
)
from backend.ocr.recognition_service import RecognitionService


ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "sample_bills" / "images"
GROUND_TRUTH_DIR = ROOT / "sample_bills" / "ground_truth"
REPORT_DIR = ROOT / "storage" / "exports"

TOTAL_PATTERN = re.compile(
    r"^\s*(?:grand\s+)?total\s*[:\-]?\s*"
    r"(?:Rs\.?|INR|₹)\s*"
    r"(\d+(?:\.\d{1,2})?)\s*$",
    re.IGNORECASE,
)


def extract_total(text: str) -> str | None:
    """Extract only an unambiguous complete total line."""

    for line in text.splitlines():
        match = TOTAL_PATTERN.fullmatch(line)

        if match:
            return match.group(1)

    return None


def main() -> None:
    """Evaluate all synthetic bills using one loaded OCR model."""

    truth_files = sorted(
    path
    for path in GROUND_TRUTH_DIR.glob("synthetic_bill_*.json")
    if re.fullmatch(r"synthetic_bill_\d{3}", path.stem)
    )

    if not truth_files:
        raise RuntimeError("No synthetic ground-truth files found.")

    service = RecognitionService()

    all_expected: list[str] = []
    all_predicted: list[str] = []

    total_correct = 0
    total_available = 0
    exact_bill_count = 0
    report_samples = []

    print("\n========== SYNTHETIC OCR BENCHMARK ==========")

    for truth_path in truth_files:
        with truth_path.open(encoding="utf-8-sig") as file:
            ground_truth = json.load(file)

        image_path = IMAGE_DIR / ground_truth["image"]

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        result = service.recognize_bill(image)

        expected_lines = ground_truth["expected_lines"]
        predicted_lines = [line.text for line in result.lines]

        metrics = evaluate_lines(
            expected_lines,
            predicted_lines,
        )

        expected_text = "\n".join(expected_lines)
        predicted_text = result.full_text

        all_expected.extend(expected_lines)
        all_predicted.extend(predicted_lines)

        expected_total = extract_total(expected_text)
        predicted_total = extract_total(predicted_text)

        if expected_total is not None:
            total_available += 1

            if expected_total == predicted_total:
                total_correct += 1

        exact_bill = (
            expected_lines == predicted_lines
        )

        if exact_bill:
            exact_bill_count += 1

        print(f"\n{image_path.name}")
        print(f"CER: {metrics.cer:.2%}")
        print(f"WER: {metrics.wer:.2%}")
        print(
            f"Exact lines: "
            f"{metrics.exact_lines}/{metrics.expected_lines}"
        )
        print(f"Expected total: {expected_total}")
        print(f"Predicted total: {predicted_total}")

        report_samples.append(
            {
                "image": image_path.name,
                "cer": metrics.cer,
                "wer": metrics.wer,
                "exact_lines": metrics.exact_lines,
                "expected_lines": metrics.expected_lines,
                "expected_total": expected_total,
                "predicted_total": predicted_total,
                "total_correct": expected_total == predicted_total,
                "exact_bill": exact_bill,
                "recognized_text": predicted_text,
            }
        )

    aggregate = evaluate_lines(
        all_expected,
        all_predicted,
    )

    total_accuracy = (
        total_correct / total_available
        if total_available
        else 0.0
    )

    report = {
        "dataset": "synthetic_kirana_bills",
        "sample_count": len(truth_files),
        "aggregate": {
            "cer": aggregate.cer,
            "wer": aggregate.wer,
            "line_accuracy": aggregate.line_accuracy,
            "exact_lines": aggregate.exact_lines,
            "expected_lines": aggregate.expected_lines,
            "exact_bill_count": exact_bill_count,
            "total_accuracy": total_accuracy,
            "total_correct": total_correct,
            "total_available": total_available,
        },
        "samples": report_samples,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "ocr_benchmark_report.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== AGGREGATE RESULTS ==========")
    print(f"Samples: {len(truth_files)}")
    print(f"CER: {aggregate.cer:.2%}")
    print(f"WER: {aggregate.wer:.2%}")
    print(f"Line accuracy: {aggregate.line_accuracy:.2%}")
    print(
        f"Exact lines: "
        f"{aggregate.exact_lines}/{aggregate.expected_lines}"
    )
    print(f"Exact bills: {exact_bill_count}/{len(truth_files)}")
    print(
        f"Financial total accuracy: "
        f"{total_correct}/{total_available} "
        f"({total_accuracy:.2%})"
    )
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
