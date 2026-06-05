#!/usr/bin/env python3
"""Run real measurements on latency and memory footprint under different CPU configurations."""

import time
import json
import subprocess
import sys
import httpx
import psutil
from pathlib import Path

BASE_URL = "http://localhost:8000"
IMAGE_PATH = Path(__file__).parent.parent / "sample_docs" / "test_sample.png"

CONFIG_A_CPUS = {
    "TesseractOCR": 0.5,
    "PaddleOCRModel": 1.0,
    "EasyOCRModel": 1.0,
    "DocTRModel": 1.0,
    "DocTRONNXModel": 2.0,
    "DotsOCRModel": 1.0,  # set to 2 so total fits on 8-core CPU
    "OCRGateway": 0.5
}

CONFIG_B_CPUS = {
    "TesseractOCR": 1.0,
    "PaddleOCRModel": 1.0,
    "EasyOCRModel": 1.0,
    "DocTRModel": 1.0,
    "DocTRONNXModel": 1.0,
    "DotsOCRModel": 1.0,
    "OCRGateway": 1.0
}


def write_serve_config(cpu_mapping):
    config = f"""proxy_location: EveryNode

http_options:
  host: 0.0.0.0
  port: 8000

applications:
  - name: ocr_pipeline
    route_prefix: /ocr
    import_path: app:app
    deployments:
      - name: TesseractOCR
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['TesseractOCR']}
      - name: PaddleOCRModel
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['PaddleOCRModel']}
      - name: EasyOCRModel
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['EasyOCRModel']}
      - name: DocTRModel
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['DocTRModel']}
      - name: DocTRONNXModel
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['DocTRONNXModel']}
      - name: DotsOCRModel
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['DotsOCRModel']}
      - name: OCRGateway
        num_replicas: 1
        ray_actor_options:
          num_cpus: {cpu_mapping['OCRGateway']}
"""
    Path("serve_config.yaml").write_text(config)
    print("Updated serve_config.yaml")


def stop_ray():
    print("Stopping Ray...")
    subprocess.run(["ray", "stop", "--force"], capture_output=True)
    time.sleep(2)


def start_serve():
    print("Starting Ray Serve...")
    # Start serve run in background
    proc = subprocess.Popen(
        ["serve", "run", "serve_config.yaml"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    # Wait for the HTTP endpoint to become healthy
    print("Waiting for serve deployments to become ready (max 60 seconds)...")
    for i in range(60):
        try:
            # Check gateway health or test with tesseract (which loads quickly)
            with open(IMAGE_PATH, "rb") as f:
                resp = httpx.post(
                    f"{BASE_URL}/ocr",
                    files={"file": ("test.png", f, "image/png")},
                    data={"model": "tesseract"},
                    timeout=5
                )
                if resp.status_code == 200:
                    print("Serve is ready!")
                    return proc
        except Exception:
            pass
        time.sleep(1)
    print("❌ Serve failed to become ready in 60s")
    return proc


def get_replica_pids():
    replicas = {}
    for p in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = p.cmdline()
            if cmd and len(cmd) > 0:
                name = cmd[0]
                if name.startswith("ray::ServeReplica:ocr_pipeline:"):
                    model_class = name.split(":")[-1]
                    # Map to the shorthand model identifier
                    model_id = None
                    if "Tesseract" in model_class:
                        model_id = "tesseract"
                    elif "Paddle" in model_class:
                        model_id = "paddleocr"
                    elif "Easy" in model_class:
                        model_id = "easyocr"
                    elif "DocTRModel" in model_class:
                        model_id = "doctr"
                    elif "DocTRONNXModel" in model_class:
                        model_id = "doctr_onnx"
                    elif "Dots" in model_class:
                        model_id = "dotsocr"
                    
                    if model_id:
                        replicas[model_id] = p.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return replicas


def run_benchmark(models_to_test):
    print("Running benchmarks...")
    stats = {}
    
    # Get initial replica PIDs
    pids = get_replica_pids()
    print(f"Discovered replica PIDs: {pids}")

    for model in models_to_test:
        print(f"\n- Measuring {model}...", flush=True)
        # Warmup / Load model
        with open(IMAGE_PATH, "rb") as f:
            resp = httpx.post(
                f"{BASE_URL}/ocr",
                files={"file": ("test.png", f, "image/png")},
                data={"model": model},
                timeout=1200
            )
        if resp.status_code != 200:
            print(f"  ❌ Warmup failed: {resp.text}")
            continue
        
        warmup_ms = resp.json()["results"][0]["time_ms"]
        print(f"  Warmup latency: {warmup_ms:.1f}ms")

        # Now measure memory (since model is loaded)
        pids = get_replica_pids()
        pid = pids.get(model)
        memory_mb = 0.0
        if pid:
            try:
                proc = psutil.Process(pid)
                memory_mb = proc.memory_info().rss / (1024 * 1024)
                print(f"  Real process memory (RSS): {memory_mb:.1f} MB")
            except Exception as e:
                print(f"  Could not get memory for PID {pid}: {e}")
        else:
            print(f"  ⚠️ Warning: No PID found for {model}")

        # Run 2 timed iterations for mean latency
        # For dotsocr VLM, we only run 1 benchmark iteration to keep runs under a reasonable duration
        runs = 1 if model == "dotsocr" else 2
        latencies = []
        for j in range(runs):
            with open(IMAGE_PATH, "rb") as f:
                t0 = time.perf_counter()
                resp = httpx.post(
                    f"{BASE_URL}/ocr",
                    files={"file": ("test.png", f, "image/png")},
                    data={"model": model},
                    timeout=1200
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
            if resp.status_code == 200:
                # Use model-reported inference time
                latencies.append(resp.json()["results"][0]["time_ms"])
        
        mean_ms = latencies[0] if len(latencies) == 1 else (sum(latencies) / len(latencies))
        print(f"  Mean inference latency: {mean_ms:.1f}ms")

        stats[model] = {
            "warmup_ms": warmup_ms,
            "mean_ms": mean_ms,
            "memory_mb": memory_mb
        }
    return stats


def main():
    if not IMAGE_PATH.exists():
        print(f"Error: test image {IMAGE_PATH} not found")
        sys.exit(1)

    all_stats = {}

    # --- RUN CONFIG A (Baseline Settings) ---
    print("\n==============================================")
    print("RUNNING CONFIG A (Baseline CPU Settings)")
    print("==============================================")
    write_serve_config(CONFIG_A_CPUS)
    stop_ray()
    serve_proc = start_serve()
    try:
        # Benchmark traditional models first, then VLM
        models_to_test = ["tesseract", "paddleocr", "easyocr", "doctr", "doctr_onnx"]
        all_stats["config_a"] = run_benchmark(models_to_test)
    finally:
        stop_ray()
        serve_proc.kill()

    # --- RUN CONFIG B (All Models restricted to 1.0 CPU) ---
    print("\n==============================================")
    print("RUNNING CONFIG B (All Models = 1.0 CPU)")
    print("==============================================")
    write_serve_config(CONFIG_B_CPUS)
    stop_ray()
    serve_proc = start_serve()
    try:
        models_to_test = ["tesseract", "paddleocr", "easyocr", "doctr", "doctr_onnx"]
        all_stats["config_b"] = run_benchmark(models_to_test)
    finally:
        stop_ray()
        serve_proc.kill()

    # Save results
    output_file = Path(__file__).parent.parent / "docs" / "real_resource_measurements.json"
    output_file.write_text(json.dumps(all_stats, indent=2))
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
