import cv2
import numpy as np

from backend.ocr.line_segmenter import LineSegmenter


def create_test_bill():
    """Create a synthetic bill with three separate text rows."""

    image = np.full((500, 800), 255, dtype=np.uint8)

    cv2.putText(
        image,
        "MILK 2 LITRE RS 60",
        (80, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        0,
        2,
    )

    cv2.putText(
        image,
        "SUGAR 1 KG RS 50",
        (80, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        0,
        2,
    )

    cv2.putText(
        image,
        "TOTAL RS 110",
        (80, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        0,
        2,
    )

    return image


def test_detects_three_separate_lines():
    image = create_test_bill()

    segmenter = LineSegmenter()
    lines = segmenter.segment(image)

    assert len(lines) == 3


def test_lines_are_sorted_top_to_bottom():
    image = create_test_bill()

    lines = LineSegmenter().segment(image)

    y_positions = [line.y for line in lines]

    assert y_positions == sorted(y_positions)


def test_line_crops_are_nonempty():
    image = create_test_bill()

    lines = LineSegmenter().segment(image)

    assert all(line.image.size > 0 for line in lines)


def test_blank_image_returns_no_lines():
    image = np.full((500, 800), 255, dtype=np.uint8)

    lines = LineSegmenter().segment(image)

    assert lines == []


def test_invalid_image_raises_error():
    segmenter = LineSegmenter()

    try:
        segmenter.segment(np.array([]))
        assert False, "Expected ValueError"
    except ValueError:
        pass