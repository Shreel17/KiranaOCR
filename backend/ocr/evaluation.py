"""Evaluation metrics for OCR recognition results."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationResult:
    cer: float
    wer: float
    line_accuracy: float
    expected_lines: int
    exact_lines: int


def edit_distance(reference: str, hypothesis: str) -> int:
    """Calculate Levenshtein edit distance."""

    previous = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution = previous[j - 1] + (
                ref_char != hyp_char
            )
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1

            current.append(
                min(substitution, insertion, deletion)
            )

        previous = current

    return previous[-1]


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate character error rate."""

    if not reference:
        return 0.0 if not hypothesis else 1.0

    return edit_distance(reference, hypothesis) / len(reference)


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate word error rate."""

    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0

    return (
        edit_distance(
            reference_words,
            hypothesis_words,
        )
        / len(reference_words)
    )


def evaluate_lines(
    expected_lines: list[str],
    predicted_lines: list[str],
) -> EvaluationResult:
    """Evaluate exact line matches and text recognition errors."""

    expected_text = "\n".join(expected_lines)
    predicted_text = "\n".join(predicted_lines)

    exact_lines = sum(
        expected == predicted
        for expected, predicted in zip(
            expected_lines,
            predicted_lines,
        )
    )

    return EvaluationResult(
        cer=calculate_cer(expected_text, predicted_text),
        wer=calculate_wer(expected_text, predicted_text),
        line_accuracy=(
            exact_lines / len(expected_lines)
            if expected_lines
            else 0.0
        ),
        expected_lines=len(expected_lines),
        exact_lines=exact_lines,
    )