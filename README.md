# KiranaOCR — Handwritten Bill OCR

KiranaOCR is an open-source OCR application designed to help small kirana shop owners digitize handwritten bills. It accepts a bill image, recognizes text, extracts structured bill information, and validates financial values to reduce manual data entry.

The backend is built with FastAPI and PaddleOCR. It is designed to run locally without paid OCR APIs.

## Project goals

- Recognize English text from bill photographs.
- Extract shop names, dates, customer names, item names, quantities, rates, and amounts.
- Reconstruct tabular bill information.
- Improve numeric recognition using targeted image crops.
- Detect ambiguous or inconsistent financial information instead of silently guessing.
- Provide an API for future web and mobile interfaces.

## Current scope

- English OCR using PaddleOCR.
- Full-page bill recognition.
- Table structure reconstruction and numeric-field recognition.
- Structured bill extraction and financial validation.
- FastAPI image-upload endpoint.

Hindi and Gujarati handwriting recognition are not currently supported.

**Important:** This is a prototype, not a universal handwriting recognition system. Handwriting styles, image quality, layouts, and numeric formats vary considerably. Recognition results should be reviewed before financial use.

## Architecture

The application follows a modular processing pipeline:

1. **Image upload:** Receive a bill image through FastAPI.
2. **Image handling:** Validate the image, apply orientation correction, and prepare it for OCR.
3. **Text recognition:** Use PaddleOCR to recognize text across the bill.
4. **Table reconstruction:** Identify table headers, columns, and item rows.
5. **Numeric recognition:** Use targeted image crops to improve recognition of rates and amounts.
6. **Field extraction:** Extract shop information, customer details, dates, items, quantities, and totals.
7. **Validation:** Check financial consistency and flag missing or ambiguous values.
8. **API response:** Return recognized text, structured bill data, and validation results.

## Technology stack

| Component | Technology |
|---|---|
| Backend API | FastAPI |
| OCR engine | PaddleOCR 3.8.0 |
| OCR runtime | PaddlePaddle 3.2.0 |
| OCR model family | PP-OCR |
| Image processing | OpenCV |
| Image handling | Pillow |
| Data validation | Pydantic |
| Testing | Pytest |
| Language | Python |

## Project structure

```text
KiranaOCR/
├── backend/
│   ├── api/
│   │   └── routes/
│   ├── core/
│   ├── extraction/
│   ├── ocr/
│   ├── schemas/
│   ├── services/
│   ├── validation/
│   └── main.py
├── docs/
├── sample_bills/
│   ├── images/
│   └── ground_truth/
├── scripts/
├── storage/
│   ├── exports/
│   ├── processed/
│   └── uploads/
├── tests/
│   ├── integration/
│   └── unit/
├── .env.example
├── .gitignore
├── requirements-api.txt
├── requirements-api-lock.txt
├── requirements.txt
└── README.md
```

## Installation

### Requirements

- Windows, Linux, or macOS
- Python 3.13
- Internet connection for the initial OCR model download
- CPU-compatible PaddlePaddle installation

The current API configuration uses CPU inference.

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd KiranaOCR
```

### 2. Create a virtual environment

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

### 3. Install API dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
```

### 4. Start the API

```bash
python -m uvicorn backend.main:app --reload
```

Open the following URLs:

- API documentation: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health`

The first startup may take longer because PaddleOCR downloads and initializes its model files.

## API usage

### Process a bill

**Endpoint:** `POST /api/v1/bills/process`

Upload a bill image using the interactive Swagger documentation at `/docs`.

Supported image formats:

- JPEG
- PNG
- WEBP

Upload safeguards:

- Maximum upload size: 10 MB
- Maximum image dimensions: 20 million pixels
- Image format verification
- Invalid and corrupt image handling
- EXIF orientation correction

The response contains recognized text, extracted bill information, and validation results.

## OCR processing improvements

KiranaOCR uses additional processing to improve numeric extraction from handwritten tables.

The table reconstruction module identifies relevant columns and associates recognized text regions with item rows.

The numeric cropper then extracts rate and amount regions for additional recognition. This helps reduce errors where small handwritten numbers are difficult to recognize in a full-page image.

The extraction and validation stages avoid automatically guessing uncertain values. For example, an ambiguous quantity should remain missing rather than being silently interpreted as a number.

## Evaluation results

### Synthetic bill evaluation

The current PaddleOCR evaluation was performed using six computer-generated synthetic bills.

| Metric | Result |
|---|---:|
| Synthetic bills evaluated | 6 |
| Expected text lines | 30 |
| Exact recognized lines | 30/30 |
| Exact bills | 6/6 |
| Financial totals extracted correctly | 6/6 |
| Bill validation passed | 6/6 |

These results apply only to the six synthetic samples. They must not be interpreted as 100% accuracy on real handwritten bills.

### Handwritten sample evaluation

An additional experiment was performed using:

`sample_bills/images/handwritten_table_test.jpeg`

The sample contains three handwritten item rows and a total of ₹315.

The integrated processing pipeline successfully extracted:

- Shop name: SHREE GENERAL STORE
- Customer: Rahul
- Items: Rice, Sugar, and Oil
- Rates: ₹60, ₹45, and ₹150
- Amounts: ₹120, ₹45, and ₹150
- Total: ₹315

Numeric crop recognition improved the extraction of the financial values in this sample. The date and one quantity remained uncertain and were not guessed.

This is a single handwritten sample, not a statistically meaningful handwriting benchmark.

### Evaluation limitations

- The synthetic evaluation contains only six bills.
- Synthetic bills do not represent the diversity of real handwriting.
- The handwritten evaluation currently contains only one sample.
- Results can vary with handwriting, lighting, camera quality, paper condition, and bill layout.
- A larger manually annotated dataset is required to measure real-world accuracy.

## Financial data safety

OCR output may contain recognition errors, especially in handwritten numbers and currency values.

KiranaOCR uses strict extraction and validation rules to reduce the risk of silently accepting incorrect financial information.

When a value cannot be reliably extracted, it may be returned as missing for manual review.

**Always verify extracted bill information before using it for accounting or financial decisions.**

## Running tests

Run the relevant test suite from the development environment:

```bash
python -m pytest tests/ -v
```

The tests cover OCR components, table reconstruction, extraction, validation, and bill-processing behavior. Some OCR engine tests mock model initialization so that model downloads are not required for those tests.

The PaddleOCR API environment and the separate TrOCR development environment should not be mixed. Install API dependencies using `requirements-api.txt`.

## Current limitations and future improvements

- Evaluate more genuinely handwritten bills.
- Improve recognition of different handwriting styles.
- Improve handwritten quantity and date extraction.
- Expand support for Hindi and Gujarati.
- Improve table reconstruction for irregular bill layouts.
- Add a frontend for image upload and manual correction.
- Improve confidence estimation and review workflows.
- Evaluate performance across different cameras and lighting conditions.

## Responsible use

KiranaOCR is an OCR assistant, not an automatic accounting authority. Users should review recognized values before relying on them.

Use synthetic or appropriately authorized sample bills during development and testing. Do not commit private customer bills, credentials, or uploaded documents to the repository.

## License and attribution

KiranaOCR uses open-source software, including PaddleOCR, PaddlePaddle, FastAPI, OpenCV, and Pillow.

Review the applicable licenses for the project dependencies and pretrained OCR models before redistribution. Third-party model weights may have separate licensing terms.

## Author

Developed as an open-source OCR project focused on helping kirana shop owners digitize bills.