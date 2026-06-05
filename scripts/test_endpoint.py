#!/usr/bin/env python3
"""Test the OCR gateway. Run: python scripts/test_endpoint.py"""

import sys
from pathlib import Path
import httpx

BASE_URL = "http://localhost:8000"


def create_test_image():
    """Create a simple test image with healthcare text."""
    from PIL import Image, ImageDraw, ImageFont

    path = Path(__file__).parent.parent / "sample_docs" / "test_sample.png"
    path.parent.mkdir(exist_ok=True)

    img = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default()

    lines = [
        "OCR Test Document",
        "Patient: John Smith",
        "DOB: 1985-03-15",
        "MRN: 123456789",
        "Diagnosis: Type 2 Diabetes",
        "Rx: Metformin 500mg",
    ]
    for i, line in enumerate(lines):
        draw.text((50, 30 + i * 55), line, fill="black", font=font)

    img.save(path)
    print(f"Created: {path}")
    return path


def test(model="auto", quality="balanced"):
    """Send a test request."""
    image_path = Path(__file__).parent.parent / "sample_docs" / "test_sample.png"
    if not image_path.exists():
        image_path = create_test_image()

    print(f"\n--- Testing model={model}, quality={quality} ---")
    try:
        with open(image_path, "rb") as f:
            resp = httpx.post(
                f"{BASE_URL}/ocr",
                files={"file": ("test.png", f, "image/png")},
                data={"model": model, "quality": quality},
                timeout=120,
            )

        if resp.status_code != 200:
            print(f"  ❌ HTTP {resp.status_code}: {resp.text}")
            return False

        data = resp.json()
        print(f"  ✅ Model: {data['model_used']}")
        print(f"  Reason: {data['routing_reason']}")
        print(f"  Time: {data['total_time_ms']:.0f}ms")
        for r in data["results"]:
            text = r.get("full_text", "")[:100]
            print(f"  [{r['model']}] {len(r.get('words', []))} words: {text}...")
        return True

    except httpx.ConnectError:
        print(f"  ❌ Can't connect to {BASE_URL}. Is Ray Serve running?")
        print("  Start it with: serve run app:app")
        return False


if __name__ == "__main__":
    # Create test image first
    create_test_image()

    # Test each mode
    passed = 0
    tests = [
        ("auto", "balanced"),
        ("auto", "fast"),
        ("auto", "best"),
        ("tesseract", "balanced"),
        ("paddleocr", "balanced"),
        ("easyocr", "balanced"),
        ("doctr", "balanced"),
        ("doctr_onnx", "balanced"),
        ("dotsocr", "balanced"),
        ("ensemble", "balanced"),
    ]

    for model, quality in tests:
        if test(model, quality):
            passed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed}/{len(tests)} passed")
    sys.exit(0 if passed == len(tests) else 1)
