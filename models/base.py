"""Base OCR model class. Keeps things simple — just predict() and info()."""

import time
import logging
from PIL import Image

logger = logging.getLogger(__name__)


class BaseOCRModel:
    """All OCR models inherit from this. Handles timing and lazy loading."""

    def __init__(self):
        self._loaded = False

    def predict(self, image: Image.Image) -> dict:
        """Run OCR on an image. Returns a simple dict with results.

        Returns:
            {
                "model": "model_name",
                "backend": "runtime_name",
                "time_ms": 123.4,
                "words": [{"text": "hello", "confidence": 0.95, "bbox": [x1,y1,x2,y2]}],
                "full_text": "hello world",
                "error": None
            }
        """
        # Lazy load on first call
        if not self._loaded:
            logger.info(f"Loading model: {self.name}")
            self.load_model()
            self._loaded = True
            logger.info(f"Model {self.name} ready")

        start = time.perf_counter()
        try:
            words = self.run_ocr(image)
            elapsed = (time.perf_counter() - start) * 1000
            full_text = " ".join(w["text"] for w in words)
            return {
                "model": self.name,
                "backend": self.backend,
                "time_ms": round(elapsed, 2),
                "words": words,
                "full_text": full_text,
                "error": None,
            }
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(f"Error in {self.name}: {e}")
            return {
                "model": self.name,
                "backend": self.backend,
                "time_ms": round(elapsed, 2),
                "words": [],
                "full_text": "",
                "error": str(e),
            }

    # Subclasses must set these
    name = "base"
    backend = "none"
    cost = 0

    def load_model(self):
        raise NotImplementedError

    def run_ocr(self, image: Image.Image) -> list[dict]:
        raise NotImplementedError
