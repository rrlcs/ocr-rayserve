# Resource & Latency Trade-off Study: OCR Servicing

## Part 1: Measured Statistics (A/B Profiling)

The following metrics were collected programmatically by deploying the models in Ray Serve, sending test requests, and querying process PIDs via `psutil`:

### Config A: Baseline CPU Settings
*   **Tesseract**: `0.5` CPU
*   **PaddleOCR**: `3.0` CPU
*   **EasyOCR**: `3.0` CPU
*   **DocTR (PyTorch)**: `4.0` CPU
*   **DocTR ONNX (ONNX Runtime)**: `2.0` CPU

### Config B: Uniform `1.0` CPU Settings
*   All models (Tesseract, PaddleOCR, EasyOCR, DocTR PyTorch, DocTR ONNX) restricted to exactly `1.0` CPU.

### A/B Comparison Table (Measured Data)

| Model | CPU Config | Warmup Latency | Mean Latency | Real Memory (RSS) |
| :--- | :--- | :---: | :---: | :---: |
| **Tesseract** | **Config A (0.5 CPU)** <br> **Config B (1.0 CPU)** | 190.9 ms <br> 189.5 ms | **189.5 ms** <br> **191.0 ms** | **140.2 MB** <br> **140.2 MB** |
| **PaddleOCR** | **Config A (3.0 CPU)** <br> **Config B (1.0 CPU)** | 1275.6 ms <br> 1249.7 ms | **1241.9 ms** <br> **1321.2 ms** | **1127.2 MB** <br> **1180.7 MB** |
| **EasyOCR** | **Config A (3.0 CPU)** <br> **Config B (1.0 CPU)** | 1685.5 ms <br> 1476.4 ms | **949.2 ms** <br> **972.7 ms** | **2298.5 MB** <br> **2169.2 MB** |
| **DocTR (PyTorch)** | **Config A (4.0 CPU)** <br> **Config B (1.0 CPU)** | 2375.1 ms <br> 2390.4 ms | **2026.8 ms** <br> **2159.9 ms** | **1589.0 MB** <br> **1564.8 MB** |
| **DocTR ONNX** | **Config A (2.0 CPU)** <br> **Config B (1.0 CPU)** | 754.4 ms <br> 809.9 ms | **711.1 ms** <br> **733.1 ms** | **603.5 MB** <br> **627.4 MB** |

---

## Part 2: Key Findings & Trade-off Analysis

### 1. Does allocating more CPUs improve performance?
*   **Tesseract**: No benefit at all. Latency is identical at **~190ms** on both 0.5 CPU and 1.0 CPU. Tesseract operates single-threaded for single-image execution, so extra CPUs are wasted. Memory is constant at **140.2 MB**.
*   **PaddleOCR**: Marginal improvement. Going from 1.0 CPU → 3.0 CPU drops latency only ~6% (1321ms → 1242ms). Memory actually decreases slightly with more CPUs (1181 MB → 1127 MB).
*   **EasyOCR**: Negligible latency difference (973ms → 949ms with 3x CPUs). EasyOCR is highly memory intensive at **~2.2–2.3 GB** regardless of CPU allocation.
*   **DocTR (PyTorch)**: Modest improvement. 4.0 CPU gives ~6% faster inference (2027ms vs 2160ms). Memory is ~1.6 GB in both cases.
*   **DocTR ONNX (ONNX Runtime)**: Small improvement. 2.0 CPU is ~3% faster (711ms → 733ms). Compared to PyTorch DocTR, it is **~3x faster** and uses **~2.5x less memory** (604–627 MB vs 1565–1589 MB).