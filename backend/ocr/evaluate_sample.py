"""Evaluate a saved OCR prediction against its ground truth."""

import json
from pathlib import Path

from backend.ocr.evaluation import evaluate_lines


ROOT = Path(__file__).resolve().parents[2]

ground_truth_path = (
    ROOT / "sample_bills/ground_truth/synthetic_bill_001.json"
)

prediction_path = (
    ROOT / "sample_bills/ground_truth/synthetic_bill_001_ocr.json"
)

with ground_truth_path.open(encoding="utf-8-sig") as file:
    ground_truth = json.load(file)

with prediction_path.open(encoding="utf-8-sig") as file:
    prediction = json.load(file)

expected_lines = ground_truth["expected_lines"]
predicted_lines = [
    line["text"] for line in prediction["lines"]
]

result = evaluate_lines(expected_lines, predicted_lines)

print("\n========== OCR EVALUATION ==========")
print(f"CER:           {result.cer:.2%}")
print(f"WER:           {result.wer:.2%}")
print(f"Line accuracy: {result.line_accuracy:.2%}")
print(f"Exact lines:   {result.exact_lines}/{result.expected_lines}")

print("\n========== LINE COMPARISON ==========")

for index, (expected, predicted) in enumerate(
    zip(expected_lines, predicted_lines),
    start=1,
):
    status = "CORRECT" if expected == predicted else "MISMATCH"

    print(f"\nLine {index}: {status}")
    print(f"Expected: {expected}")
    print(f"Predicted: {predicted}")

if len(expected_lines) != len(predicted_lines):
    print("\nWARNING: Expected and predicted line counts differ.")