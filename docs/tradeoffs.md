# OCR Model Trade-offs & Inference Engine Analysis

This document outlines the performance, accuracy, memory, and cost characteristics of the implemented OCR models, with a special focus on the comparison between PyTorch and ONNX Runtime backends.

---

## Model Comparison Matrix

The following table summarizes the characteristics of each model when running on a CPU-only environment (Apple M3 Silicon):

| Model | Backend Engine | Memory Footprint | Avg Latency (CPU) | Accuracy | Cost Weight | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tesseract** | Tesseract C++ | ~50MB | ~116ms | ⭐⭐ | 1 (Cheapest) | Clean printed text |
| **PaddleOCR** | PaddlePaddle | ~200MB | ~744ms | ⭐⭐⭐⭐ | 2 | Tables, forms, layout parsing |
| **EasyOCR** | PyTorch | ~500MB | ~620ms | ⭐⭐⭐ | 3 | Multilingual & scene text |
| **DocTR** | PyTorch + HF | ~350MB | ~1279ms | ⭐⭐⭐⭐ | 4 | High-accuracy document OCR |
| **DocTR ONNX** | **ONNX Runtime** | ~300MB | **~300ms** | ⭐⭐⭐⭐ | 4 (Accelerated) | High-speed, high-accuracy OCR |
| **dots.ocr** | Transformers (VLM) | ~3.5GB | 5s - 30s | ⭐⭐⭐⭐⭐ | 5 (Most Expensive) | Formulas, charts, dense tables |

---

## PyTorch vs. ONNX Runtime Comparison (DocTR A/B Test)

To satisfy the requirement of experimenting with alternative serving engines, we deployed the **exact same model architecture** (`db_mobilenet_v3_large` + `crnn_mobilenet_v3_large`) using two different backends:
1. **PyTorch Engine** (`python-doctr` with native PyTorch)
2. **ONNX Runtime Engine** (`onnxtr` with ONNX Runtime CPU execution provider)

### Key Benchmarking Results (3 trials on a standard healthcare text image)

| Metric | PyTorch Engine (`doctr`) | ONNX Runtime Engine (`doctr_onnx`) | ONNX Speedup / Improvement |
| :--- | :--- | :--- | :--- |
| **Warmup (Cold Start)** | 1564.8 ms | **429.6 ms** | **3.6x Faster** |
| **Mean Latency** | 1279.2 ms | **300.0 ms** | **4.2x Faster** |
| **Min Latency** | 1255.0 ms | **292.7 ms** | **4.3x Faster** |
| **Max Latency** | 1319.3 ms | **314.0 ms** | **4.2x Faster** |
| **Accuracy (Words Found)** | 17 / 17 | 17 / 17 | **Identical Output** |

### Why ONNX Runtime is 4x Faster on CPU
1. **Graph Optimizations**: ONNX Runtime performs node fusing, constant folding, and redundant elimination on the execution graph prior to running inference.
2. **Framework Overhead Elimination**: PyTorch carries extensive python/C++ wrapper overhead, multi-device tracking, and memory allocator complexities that are slow for single-image CPU workloads. ONNX Runtime is built purely for fast, stripped-down inference.
3. **Optimized CPU Kernels**: ONNX Runtime includes highly optimized CPU operators (like MLAS and OpenMP threading) designed specifically to run matrix multiplications efficiently on desktop processors.

---

## Architecture & Infrastructure Trade-offs

### 1. Scaling and Resource Management
*   **Tesseract** is highly lightweight. You can run 4–8 replicas on a single CPU core without memory issues.
*   **ONNX Runtime** models (like `doctr_onnx`) scale exceptionally well. They have a smaller memory footprint than PyTorch, meaning you can configure higher replica counts in Ray Serve.
*   **dots.ocr (VLM)** is not suitable for local CPU execution due to its 1.7B/3B parameter size. For production, it must be deployed on GPU workers and served using **vLLM** to allow dynamic batching and speedups up to 10x.

### 2. Deployment Recommendations
*   **Local Development**: Use Tesseract, PaddleOCR, and DocTR ONNX for rapid local iterations without running out of RAM or CPU cores.
*   **Kubernetes / Cloud Production**:
    *   Route simple/low-resolution documents to Tesseract to save on cost.
    *   Route standard document parsing requests to `doctr_onnx` (ONNX Runtime) rather than PyTorch to reduce pod sizing and double CPU throughput.
    *   Use GPU nodes with KubeRay autoscaling for `dots.ocr` and route only complex multi-modal documents there to keep cost weights down.
