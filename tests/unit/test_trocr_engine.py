
from unittest.mock import MagicMock, patch

import pytest
import torch

from backend.ocr.trocr_engine import TrOCREngine


@pytest.fixture
def mocked_engine():
    with (
        patch(
            "backend.ocr.trocr_engine.TrOCRProcessor.from_pretrained"
        ) as processor_loader,
        patch(
            "backend.ocr.trocr_engine.VisionEncoderDecoderModel.from_pretrained"
        ) as model_loader,
    ):
        processor = MagicMock()
        model = MagicMock()

        processor_loader.return_value = processor
        model_loader.return_value = model

        engine = TrOCREngine(device="cpu")

        yield engine, processor, model


def test_default_num_beams_is_three(mocked_engine):
    engine, _, _ = mocked_engine

    assert engine.num_beams == 3


def test_greedy_decoding_can_be_selected(mocked_engine):
    engine, _, _ = mocked_engine

    greedy_engine = TrOCREngine.__new__(TrOCREngine)
    greedy_engine.num_beams = 1

    assert greedy_engine.num_beams == 1


@pytest.mark.parametrize("num_beams", [0, -1])
def test_invalid_num_beams_is_rejected(num_beams):
    with pytest.raises(ValueError, match="num_beams"):
        TrOCREngine(device="cpu", num_beams=num_beams)


def test_recognition_uses_configured_beam_count(mocked_engine):
    engine, processor, model = mocked_engine

    pixel_values = torch.zeros((1, 3, 384, 384))
    processor.return_value.pixel_values = pixel_values

    generated = MagicMock()
    generated.sequences = torch.tensor([[0, 2]])
    generated.scores = ()

    model.generate.return_value = generated
    processor.batch_decode.return_value = ["Test bill"]

    from PIL import Image

    engine.recognize(Image.new("RGB", (100, 50), "white"))

    assert model.generate.call_args.kwargs["num_beams"] == 3
