# KiranaOCR Environment Setup

This guide explains how to install and run the current PaddleOCR-based KiranaOCR API.

## Requirements

- Windows 10/11, Linux, or macOS
- Python 3.13
- Git
- Internet connection for the initial OCR model download

The current API runs using CPU-based PaddlePaddle. An NVIDIA GPU is not required.

## 1. Clone the repository

```powershell
git clone <your-repository-url>
cd KiranaOCR
```

## 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.13 -m venv .venv-paddle
.\.venv-paddle\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.13 -m venv .venv-paddle
source .venv-paddle/bin/activate
```

## 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
```

## 4. Verify installation

```powershell
python -c "import paddle; import paddleocr; import fastapi; print('PaddlePaddle:', paddle.__version__); print('PaddleOCR:', paddleocr.__version__); print('FastAPI:', fastapi.__version__)"
```

Check dependency consistency:

```powershell
python -m pip check
```

## 5. Start the API

```powershell
python -m uvicorn backend.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

The first startup may take longer because PaddleOCR needs to download and initialize its model files.

## 6. Process a bill

Open the Swagger documentation:

http://127.0.0.1:8000/docs

Find `POST /api/v1/bills/process`, select a JPEG, PNG, or WEBP bill image, and submit it.

The API returns recognized text, extracted bill information, and validation results.

## 7. Dependency lockfile

The repository includes `requirements-api-lock.txt`, a snapshot of the working PaddleOCR environment.

For the normal installation, use `requirements-api.txt`.

For a closer reproduction of the captured environment, use:

```powershell
python -m pip install -r requirements-api-lock.txt
```

## 8. Legacy TrOCR environment

The repository also retains older TrOCR components and a separate dependency snapshot.

These are not required to run the current PaddleOCR API.

Do not install the legacy TrOCR dependencies into `.venv-paddle`. Keep the environments separate.

## Troubleshooting

- If PowerShell blocks virtual environment activation, review your local PowerShell execution policy.
- If model initialization fails, check your internet connection and retry.
- If the API cannot start, verify that the virtual environment is activated and the API dependencies are installed.
- If an uploaded image is rejected, check its format, file size, and image dimensions.