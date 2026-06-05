#!/usr/bin/env python3
"""Benchmark each OCR model. Run: python scripts/benchmark.py"""

import time
import json
import statistics
from pathlib import Path
import httpx

BASE_URL = "http://localhost:8000"
MODELS = ["tesseract", "paddleocr", "easyocr", "doctr", "doctr_onnx", "dotsocr"]
ITERATIONS = 3


def benchmark():
    image_path = Path(__file__).parent.parent / "sample_docs" / "test_sample.png"
    if not image_path.exists():
        print("No test image. Run: python scripts/test_endpoint.py first")
        return

    results = []

    for model in MODELS:
        print(f"\nBenchmarking {model}...", end=" ", flush=True)

        # Warm up (loads the model)
        with open(image_path, "rb") as f:
            resp = httpx.post(
                f"{BASE_URL}/ocr",
                files={"file": ("test.png", f, "image/png")},
                data={"model": model},
                timeout=300,
            )
        if resp.status_code != 200:
            print(f"❌ Failed: {resp.text}")
            continue

        warmup = resp.json()["results"][0]["time_ms"]
        print(f"warmup={warmup:.0f}ms", end=" ", flush=True)

        # Benchmark runs
        times = []
        for _ in range(ITERATIONS):
            with open(image_path, "rb") as f:
                resp = httpx.post(
                    f"{BASE_URL}/ocr",
                    files={"file": ("test.png", f, "image/png")},
                    data={"model": model},
                    timeout=120,
                )
            if resp.status_code == 200:
                times.append(resp.json()["results"][0]["time_ms"])

        if times:
            result = {
                "model": model,
                "backend": resp.json()["results"][0]["backend"],
                "warmup_ms": round(warmup, 1),
                "mean_ms": round(statistics.mean(times), 1),
                "min_ms": round(min(times), 1),
                "max_ms": round(max(times), 1),
                "words": len(resp.json()["results"][0].get("words", [])),
            }
            results.append(result)
            print(f"mean={result['mean_ms']:.0f}ms")

    # Print table
    print(f"\n{'Model':<12} {'Backend':<20} {'Warmup':<10} {'Mean':<10} {'Min':<10} {'Max':<10} {'Words':<8}")
    print("-" * 80)
    for r in results:
        print(f"{r['model']:<12} {r['backend']:<20} {r['warmup_ms']:<10} {r['mean_ms']:<10} {r['min_ms']:<10} {r['max_ms']:<10} {r['words']:<8}")

    # Save
    out = Path(__file__).parent.parent / "docs"
    out.mkdir(exist_ok=True)
    (out / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out / 'benchmark_results.json'}")


if __name__ == "__main__":
    benchmark()
