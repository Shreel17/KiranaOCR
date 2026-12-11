
"""Secure bill image upload and processing endpoints."""

from io import BytesIO

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
import warnings

router = APIRouter(prefix="/api/v1/bills", tags=["Bills"])

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}


@router.post("/process")
async def process_bill(
    request: Request,
    file: UploadFile = File(...),
):
    """Upload a bill photograph and return extracted information."""

    try:
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail="Only JPEG, PNG, and WEBP images are supported.",
            )

        contents = await file.read(MAX_UPLOAD_SIZE + 1)

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        if len(contents) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB upload limit.",
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning,
                )

                with Image.open(BytesIO(contents)) as source:
                    if source.format not in ALLOWED_FORMATS:
                        raise HTTPException(
                            status_code=415,
                            detail="Unsupported image format.",
                        )

                    width, height = source.size

                    if (
                        width <= 0
                        or height <= 0
                        or width * height > MAX_IMAGE_PIXELS
                    ):
                        raise HTTPException(
                            status_code=413,
                            detail="Image dimensions exceed the allowed limit.",
                        )

                    source.load()

                    image = ImageOps.exif_transpose(source).convert("RGB")

        except HTTPException:
            raise

        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            OSError,
            ValueError,
        ) as exc:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid or safe image.",
            ) from exc

        service = request.app.state.bill_processing_service
        result = service.process(image)

        return {
            "recognized_text": result.recognized_text,
            "bill": result.bill.model_dump(mode="json"),
            "validation": {
                "is_valid": result.validation.is_valid,
                "issues": [
                    {
                        "code": issue.code,
                        "message": issue.message,
                        "severity": issue.severity,
                    }
                    for issue in result.validation.issues
                ],
            },
        }

    finally:
        await file.close()
