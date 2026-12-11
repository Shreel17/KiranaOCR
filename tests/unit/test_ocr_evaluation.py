from backend.ocr.evaluation import (
    calculate_cer,
    calculate_wer,
    edit_distance,
    evaluate_lines,
)


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3


def test_cer_perfect_match():
    assert calculate_cer("hello", "hello") == 0.0


def test_wer_perfect_match():
    assert calculate_wer("hello world", "hello world") == 0.0


def test_evaluate_lines():
    result = evaluate_lines(
        ["Milk 2 litre Rs 60", "Sugar 1 kg Rs 50"],
        ["Milk 2 litre Rs 60", "Sugar 1 kg Rs 50"],
    )

    assert result.cer == 0.0
    assert result.wer == 0.0
    assert result.line_accuracy == 1.0
    assert result.exact_lines == 2

def test_cer_detects_character_errors():
    assert calculate_cer("Shree", "three") > 0.0


def test_wer_detects_word_errors():
    assert calculate_wer("Total Rs 110", "Total Rs 1 10") > 0.0


def test_empty_reference():
    assert calculate_cer("", "") == 0.0
    assert calculate_wer("", "") == 0.0


def test_line_accuracy_with_mismatches():
    result = evaluate_lines(
        ["Shop Name", "Milk 2 litre Rs 60"],
        ["Wrong Name", "Milk 2 litre Rs 60"],
    )

    assert result.exact_lines == 1
    assert result.line_accuracy == 0.5