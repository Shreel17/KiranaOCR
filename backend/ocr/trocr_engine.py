
"""TrOCR-based English handwritten text-line recognition."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from backend.ocr.base import OcrEngine, OcrResult

logger = logging.getLogger(__name__)


class TrOCREngine(OcrEngine):
    """Recognize individual English handwriting lines using TrOCR."""

    MODEL_NAME = "microsoft/trocr-base-handwritten"

    def __init__(
        self,
        device: Optional[str] = None,
        model_name: str = MODEL_NAME,
        max_new_tokens: int = 128,
        num_beams: int = 3,
    ) -> None:
        self.device = self._resolve_device(device)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

        if self.max_new_tokens <= 0:
         raise ValueError("max_new_tokens must be greater than zero")

        if self.num_beams < 1:
         raise ValueError("num_beams must be at least 1")

        logger.info("Loading TrOCR model: %s", self.model_name)

        self.processor = TrOCRProcessor.from_pretrained(
            self.model_name,
            use_fast=False,
        )

        self.model = VisionEncoderDecoderModel.from_pretrained(
        self.model_name,
        use_safetensors=True,
        )

        # TrOCR generation uses encoder sequence features.
        # The ViT pooler is not used by the encoder-decoder path.
        self.model.encoder.pooler = None

        self.model.to(self.device)
        self.model.eval()

        logger.info("TrOCR loaded successfully on %s", self.device)

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        """Select a supported inference device."""

        if device is None:
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        selected = torch.device(device)

        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")

        return selected

    @torch.inference_mode()
    def recognize(self, image: Image.Image) -> OcrResult:
        """Recognize text from one image containing a single text line."""

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image instance")

        if image.width < 1 or image.height < 1:
            raise ValueError("Input image must not be empty")

        rgb_image = image.convert("RGB")

        pixel_values = self.processor(
            images=rgb_image,
            return_tensors="pt",
        ).pixel_values.to(self.device)

        generated = self.model.generate(
            pixel_values,
            max_new_tokens=self.max_new_tokens,
            num_beams=self.num_beams,
            return_dict_in_generate=True,
            output_scores=True,
        )

        text = self.processor.batch_decode(
            generated.sequences,
            skip_special_tokens=True,
        )[0].strip()

        # This is a token-generation score, not a calibrated probability
        # that the entire recognized line is correct.
        confidence = self._estimate_confidence(generated)

        return OcrResult(
            text=text,
            confidence=confidence,
            engine="trocr-base-handwritten",
            language="en",
        )

    @staticmethod
    def _estimate_confidence(generated) -> Optional[float]:
        """Estimate mean generated-token confidence when scores exist."""

        if not generated.scores:
            return None

        token_confidences = []

        for step_scores, token_ids in zip(
            generated.scores,
            generated.sequences[:, 1:].T,
        ):
            probabilities = torch.softmax(step_scores.float(), dim=-1)
            selected = probabilities.gather(
                dim=1,
                index=token_ids.unsqueeze(1),
            )
            token_confidences.append(selected)

        if not token_confidences:
            return None

        mean_confidence = torch.cat(
            token_confidences,
            dim=1,
        ).mean().item()

        return round(float(mean_confidence), 4)
