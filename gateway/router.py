"""OCR Gateway Router — routes requests to the best model.

Simple routing logic:
- quality=fast    → Tesseract (cheapest)
- quality=balanced → PaddleOCR (best cost/accuracy ratio)
- quality=best    → DocTR (highest accuracy among traditional OCR)
- model=dotsocr   → dots.ocr VLM (most capable, for complex docs)
- model=ensemble  → run all models in parallel
- model=<name>    → use that specific model
- model=auto      → analyze image and pick the best model
"""

import asyncio
import time
import uuid
import logging

from PIL import Image
from ray import serve
from ray.serve.handle import DeploymentHandle
from starlette.requests import Request
from starlette.responses import JSONResponse

from utils.preprocessing import load_image

logger = logging.getLogger(__name__)

# File size thresholds for auto-routing
SMALL = 100_000     # 100KB
LARGE = 1_000_000   # 1MB


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0.5})
class OCRGateway:
    """Gateway that accepts images/PDFs and routes to the right OCR model."""

    def __init__(self, tesseract, paddleocr, easyocr, doctr, doctr_onnx, dotsocr):
        self.models = {
            "tesseract": tesseract,
            "paddleocr": paddleocr,
            "easyocr": easyocr,
            "doctr": doctr,
            "doctr_onnx": doctr_onnx,
            "dotsocr": dotsocr,
        }

    async def __call__(self, request: Request) -> JSONResponse:
        start = time.perf_counter()

        # Parse the request
        form = await request.form()
        file = form.get("file")
        if not file:
            return JSONResponse({"error": "No file. Send as multipart form: -F 'file=@image.png'"}, status_code=400)

        file_bytes = await file.read()
        content_type = file.content_type or "image/png"
        model_choice = form.get("model", "auto")
        quality = form.get("quality", "balanced")

        # Validate model choice
        valid_models = list(self.models.keys()) + ["auto", "ensemble"]
        if model_choice not in valid_models:
            return JSONResponse({"error": f"Invalid model. Choose from: {valid_models}"}, status_code=400)

        # Load images from file
        try:
            images = load_image(file_bytes, content_type)
        except Exception as e:
            return JSONResponse({"error": f"Failed to load image: {e}"}, status_code=400)

        # Decide which model to use
        selected, reason = self._route(model_choice, quality, len(file_bytes))

        # Run OCR
        all_results = []
        for i, image in enumerate(images):
            if selected == "ensemble":
                results = await self._run_ensemble(image)
                all_results.extend(results)
            else:
                result = await self.models[selected].predict.remote(image)
                if len(images) > 1:
                    result["model"] = f"{result['model']} (page {i+1})"
                all_results.append(result)

        total_ms = (time.perf_counter() - start) * 1000

        return JSONResponse({
            "request_id": str(uuid.uuid4()),
            "model_used": selected,
            "routing_reason": reason,
            "quality": quality,
            "file_size_bytes": len(file_bytes),
            "pages": len(images),
            "results": all_results,
            "total_time_ms": round(total_ms, 2),
        })

    def _route(self, model_choice: str, quality: str, file_size: int) -> tuple[str, str]:
        """Pick the best model. Returns (model_name, reason)."""

        # Explicit model selection
        if model_choice not in ("auto", "ensemble"):
            return model_choice, f"User selected '{model_choice}'"

        if model_choice == "ensemble":
            return "ensemble", "Ensemble mode: running all models"

        # Quality-based routing
        if quality == "fast":
            return "tesseract", "quality=fast → cheapest/fastest model"
        if quality == "best":
            return "doctr_onnx", "quality=best → highest accuracy model (accelerated via ONNX Runtime)"

        # Auto routing based on file size (balanced quality)
        if file_size < SMALL:
            return "tesseract", f"Small file ({file_size}B) → Tesseract (cost-optimized)"
        elif file_size < LARGE:
            return "paddleocr", f"Medium file ({file_size}B) → PaddleOCR (balanced)"
        else:
            return "easyocr", f"Large file ({file_size}B) → EasyOCR (versatile)"

    async def _run_ensemble(self, image: Image.Image) -> list[dict]:
        """Run all models in parallel and return all results."""
        tasks = [handle.predict.remote(image) for handle in self.models.values()]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        output = []
        for name, result in zip(self.models.keys(), results):
            if isinstance(result, Exception):
                output.append({"model": name, "error": str(result), "words": [], "full_text": ""})
            else:
                output.append(result)
        return output
