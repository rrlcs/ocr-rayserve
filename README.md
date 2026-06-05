# OCR Pipeline with Ray Serve

A lightweight demo of **5+ OCR models** served behind a Ray Serve gateway that dynamically routes requests based on quality requirements, file size, or specific model preference.

## Models & Engines

We demonstrate **four distinct serving engines** in one pipeline:
1. **ONNX Runtime Engine**: DocTR ONNX (`doctr_onnx` - accelerated inference)
2. **PyTorch Engine**: DocTR (`doctr` - standard PyTorch version), EasyOCR (`easyocr`), and dots.ocr (`dotsocr` - HF Transformers VLM)
3. **PaddlePaddle Engine**: PaddleOCR (`paddleocr`)
4. **Tesseract C++ Engine**: Tesseract (`tesseract`)

---

## Quick Start (Local)

### 1. Install System Dependencies

```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt-get install tesseract-ocr
```

### 2. Set Up Python Environment

This project uses `uv` for package management.

```bash
# Install dependencies & create virtual environment
uv sync

# Activate virtual environment
source .venv/bin/activate
```

### 3. Start Ray Serve

To start the server with the default configuration:
```bash
serve run app:app
```

Or start with the CPU-allocated config:
```bash
serve run serve_config.yaml
```
The server will start at `http://localhost:8000`. Models are loaded lazily upon their first request. 

You can monitor the active deployments, system resources, and Ray actor statuses on the **Ray Dashboard** at [http://localhost:8265](http://localhost:8265).

### 4. Test the Endpoints

Run the integration test script to generate a sample healthcare document and verify all routing rules and model endpoints:
```bash
python scripts/test_endpoint.py
```

Or test manually with `curl`:
```bash
# 1. Automatic size-based routing
curl -X POST http://localhost:8000/ocr -F "file=@sample_docs/test_sample.png"

# 2. Fast mode (uses Tesseract)
curl -X POST http://localhost:8000/ocr -F "file=@sample_docs/test_sample.png" -F "quality=fast"

# 3. Best quality (uses DocTR ONNX)
curl -X POST http://localhost:8000/ocr -F "file=@sample_docs/test_sample.png" -F "quality=best"

# 4. Ensemble mode (runs all models and returns results in parallel)
curl -X POST http://localhost:8000/ocr -F "file=@sample_docs/test_sample.png" -F "model=ensemble"
```

---

## Running the Experiments & Benchmarks

We have two main scripts to measure performance and resource usage:

### 1. Latency Benchmark
Measures the inference latency (warmup and subsequent runs) for each model:
```bash
python scripts/benchmark.py
```
Results are saved to `docs/benchmark_results.json`.

### 2. Resource & CPU Configuration Benchmark
Automates A/B profiling under different CPU limits:
* **Config A**: Baseline CPU settings (varying fractional allocations e.g., Tesseract 0.5 CPU, PaddleOCR 1.0 CPU, DocTR ONNX 2.0 CPU).
* **Config B**: Uniform `1.0` CPU settings for all models.

Run the experiment:
```bash
python scripts/benchmark_resources.py
```
This script updates `serve_config.yaml`, restarts Ray, profiles real memory usage (RSS) via `psutil`, and outputs the raw data to `docs/real_resource_measurements.json`.

### Analysis & Findings
For a detailed analysis of the performance trade-offs, resource consumption, and recommendations, see the **[Resource & Latency Trade-off Study](tradeoff_study.md)**.

---

## API Reference

### `POST /ocr`

| Parameter | Values | Default | Routing/Behavior |
| :--- | :--- | :---: | :--- |
| `file` | Image/PDF | *Required* | Upload via multipart form data |
| `model` | `auto`, `tesseract`, `paddleocr`, `easyocr`, `doctr`, `doctr_onnx`, `dotsocr`, `ensemble` | `auto` | Choose a specific model, or run `ensemble` to query all. |
| `quality` | `fast`, `balanced`, `best` | `balanced` | Overrides routing heuristics with speed vs. accuracy preference. |

#### Dynamic Routing Logic (when `model=auto`)
* `quality=fast` $\rightarrow$ **Tesseract** (Fastest, low resource)
* `quality=best` $\rightarrow$ **DocTR ONNX** (High accuracy, ONNX-accelerated)
* File size $< 100\text{ KB}$ $\rightarrow$ **Tesseract**
* File size between $100\text{ KB}$ and $1\text{ MB}$ $\rightarrow$ **PaddleOCR** (Balanced cost/accuracy)
* File size $> 1\text{ MB}$ $\rightarrow$ **EasyOCR** (Handles complex layout)
