
"""FastAPI application entry point."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.routes.bills import router as bills_router
from backend.ocr.numeric_cell_recognizer import NumericCellRecognizer
from backend.ocr.ollama_engine import OllamaOCREngine
from backend.ocr.paddle_engine import PaddleOCREngine
from backend.services.bill_processing_service import (
    BillProcessingService,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared OCR services during application startup."""

    paddle_engine = PaddleOCREngine(
        language="en",
        use_gpu=False,
    )

    numeric_recognizer = NumericCellRecognizer(
        engine=paddle_engine,
    )

    ollama_engine = OllamaOCREngine(
        model=os.getenv(
            "OLLAMA_MODEL",
            "qwen3-vl:2b-instruct",
        ),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        timeout=float(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
        ),
    )

    app.state.bill_processing_service = BillProcessingService(
        paddle_engine=paddle_engine,
        numeric_cell_recognizer=numeric_recognizer,
        ollama_engine=ollama_engine,
    )

    yield

    app.state.bill_processing_service = None


app = FastAPI(
    title="KiranaOCR API",
    description=(
        "Handwritten kirana bill OCR, structured extraction,"
        "and financial validation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(bills_router)


@app.get("/", tags=["Health"])
async def root():
    """Return basic API information."""

    return {
        "name": "KiranaOCR API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health", tags=["Health"])
async def health():
    """Return application health."""

    return {
        "status": "healthy",
    }
