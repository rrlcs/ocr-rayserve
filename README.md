# OCR Pipeline with Ray Serve

5 OCR models behind a Ray Serve gateway that routes requests to the best model based on cost and speed.

## Models

| # | Model | Backend | Cost | Best For |
|---|-------|---------|------|----------|
| 1 | **Tesseract** | C++ engine | 1 (cheapest) | Clean printed text |
| 2 | **PaddleOCR** | PaddlePaddle | 2 | Tables, forms, structured docs |
| 3 | **EasyOCR** | PyTorch | 3 | Multilingual, scene text |
| 4 | **DocTR** | PyTorch + HuggingFace | 4 | High-accuracy document OCR |
| 5 | **DocTR ONNX** | ONNX Runtime | 4 | Ultra-fast document OCR |
| 6 | **dots.ocr** | HF Transformers (VLM) | 5 (most capable) | Complex docs, formulas, charts |

**Four distinct serving engines** demonstrated:
1. **ONNX Runtime Engine** — DocTR ONNX (`doctr_onnx`)
2. **PyTorch Engine** — EasyOCR, DocTR, dots.ocr
3. **PaddlePaddle Engine** — PaddleOCR
4. **Tesseract C++ Engine** — Tesseract

## How It Works

```
Client POST /ocr (image + model + quality)
    │
    ▼
┌────────────────────────────────┐
│   OCR Gateway (Ray Serve)      │
│                                │
│   quality=fast  → Tesseract    │
│   quality=best  → DocTR        │
│   model=auto    → pick by size │
│   model=ensemble → all models  │
└──┬──────┬──────┬──────┬────┬───┘
   │      │      │      │    │
   ▼      ▼      ▼      ▼    ▼
Tesseract PaddleOCR EasyOCR DocTR dots.ocr
```

---

## Quick Start (Local)

### 1. Install system dependencies

```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt-get install tesseract-ocr
```

### 2. Install Python dependencies

```bash
uv sync
source .venv/bin/activate
```

### 3. Start Ray Serve

```bash
serve run app:app
```

That's it! The server is at `http://localhost:8000`. Models load lazily on first request.

### 4. Test it

```bash
# Create test image and run all tests
python scripts/test_endpoint.py
```

Or use curl directly:

```bash
# Auto routing
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png"

# Pick a specific model
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png" \
  -F "model=paddleocr"

# Fast mode (uses Tesseract)
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png" \
  -F "quality=fast"

# Best quality (uses DocTR)
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png" \
  -F "quality=best"

# dots.ocr VLM
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png" \
  -F "model=dotsocr"

# Run ALL models on the same image
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png" \
  -F "model=ensemble"
```

### 5. Benchmark

```bash
python scripts/benchmark.py
```

---

## API

### `POST /ocr`

| Parameter | Values | Default | Description |
|-----------|--------|---------|-------------|
| `file` | image/PDF | required | Upload via multipart form |
| `model` | `auto`, `tesseract`, `paddleocr`, `easyocr`, `doctr`, `doctr_onnx`, `dotsocr`, `ensemble` | `auto` | Which model to use |
| `quality` | `fast`, `balanced`, `best` | `balanced` | Speed vs accuracy preference |

**Response:**
```json
{
  "request_id": "uuid",
  "model_used": "paddleocr",
  "routing_reason": "Medium file (150000B) → PaddleOCR (balanced)",
  "quality": "balanced",
  "file_size_bytes": 150000,
  "pages": 1,
  "results": [
    {
      "model": "paddleocr",
      "backend": "paddlepaddle",
      "time_ms": 234.5,
      "words": [
        {"text": "Patient", "confidence": 0.97, "bbox": [50, 100, 180, 130]}
      ],
      "full_text": "Patient Name John Smith ...",
      "error": null
    }
  ],
  "total_time_ms": 250.3
}
```

---

## Routing Logic

The gateway picks the cheapest model that can handle the input:

| Condition | Model | Cost | Why |
|-----------|-------|------|-----|
| `quality=fast` | Tesseract | 1 | Fastest, lowest resource usage |
| Small file (<100KB) | Tesseract | 1 | Overkill to use heavy models |
| Medium file (100KB-1MB) | PaddleOCR | 2 | Best accuracy/cost ratio |
| Large file (>1MB) | EasyOCR | 3 | Handles complex images well |
| `quality=best` | DocTR ONNX | 4 | Highest accuracy, accelerated via ONNX Runtime |
| `model=dotsocr` | dots.ocr | 5 | VLM — understands layout, tables, formulas |
| `model=ensemble` | All | 15 | Runs everything, compare results |

---

## Deploy on Docker

```bash
# Build
docker build -t ocrrayserve .

# Run
docker run -p 8000:8000 ocrrayserve

# Test
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png"
```

---

## Deploy on Kubernetes (KubeRay)

### 1. Install KubeRay operator

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update
helm install kuberay-operator kuberay/kuberay-operator \
  --namespace ray-system --create-namespace
```

### 2. Build and push Docker image

```bash
docker build -t your-registry/ocrrayserve:latest .
docker push your-registry/ocrrayserve:latest
```

### 3. Update the image in the manifest

Edit `k8s/ray-service.yaml` and replace `your-registry/ocrrayserve:latest` with your actual image.

### 4. Deploy

```bash
kubectl apply -f k8s/ray-service.yaml
```

### 5. Access the service

```bash
# Port-forward to access locally
kubectl port-forward svc/ocr-pipeline-serve-svc 8000:8000

# Test
curl -X POST http://localhost:8000/ocr \
  -F "file=@sample_docs/test_sample.png"
```

### 6. Monitor

```bash
# Check status
kubectl get rayservice ocr-pipeline

# View Ray Dashboard
kubectl port-forward svc/ocr-pipeline-head-svc 8265:8265
# Open http://localhost:8265
```

---

## Project Structure

```
ocrrayserve/
├── app.py                        # Entry point: serve run app:app
├── serve_config.yaml             # Ray Serve config
├── Dockerfile                    # Container build
├── k8s/
│   └── ray-service.yaml          # Kubernetes deployment
├── models/
│   ├── base.py                   # Simple base class (timing, lazy load)
│   ├── tesseract_ocr.py          # Tesseract (C++ engine)
│   ├── paddle_ocr.py             # PaddleOCR (PaddlePaddle)
│   ├── easyocr_model.py          # EasyOCR (PyTorch)
│   ├── doctr_model.py            # DocTR (PyTorch + HuggingFace)
│   ├── doctr_onnx.py             # DocTR ONNX (ONNX Runtime)
│   └── dotsocr_model.py          # dots.ocr (HF Transformers VLM)
├── gateway/
│   └── router.py                 # Smart routing logic
├── utils/
│   └── preprocessing.py          # Image/PDF loading
├── scripts/
│   ├── test_endpoint.py          # Integration tests
│   └── benchmark.py              # Performance benchmarks
├── sample_docs/                  # Test images
└── docs/
    └── tradeoffs.md              # Trade-off analysis
```

## Trade-offs

See [docs/tradeoffs.md](docs/tradeoffs.md) for detailed analysis.

**TL;DR:**
- **Tesseract**: 10-50x faster than deep learning models, but poor on complex layouts
- **PaddleOCR**: Best accuracy/speed balance, great for structured docs
- **EasyOCR**: Most versatile, but slower on CPU
- **DocTR**: Highest accuracy via ViT, but heaviest
- **dots.ocr**: Most capable (VLM-based), but needs GPU for production speed

**Production recommendations:**
- Use **vLLM** to serve dots.ocr (10x faster than raw transformers)
- Use **ONNX Runtime** to speed up Tesseract/PaddleOCR/EasyOCR on CPU
- Deploy on **Kubernetes with KubeRay** for autoscaling
- Add **GPU workers** for DocTR and dots.ocr
