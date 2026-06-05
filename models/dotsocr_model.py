"""dots.ocr — Vision-Language Model backend via Moondream2.

Backend: HuggingFace Transformers (moondream2 VLM)
Cost: 5 (VLM-based, highest capability but slow on CPU)

We use vikhyatk/moondream2 as a lightweight (1.6B parameter) public VLM.
It can parse tables, formulas, charts, and reads visual context.
"""

import logging
from PIL import Image
from ray import serve
from models.base import BaseOCRModel

logger = logging.getLogger(__name__)

MODEL_ID = "vikhyatk/moondream2"
# Use a pinned revision for production stability
REVISION = "2025-06-21"


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 2})
class DotsOCRModel(BaseOCRModel):

    name = "dotsocr"
    backend = "transformers-vlm-moondream"
    cost = 5

    def load_model(self):
        import torch
        # Disable MPS backend globally to prevent CPU/MPS tensor mixing errors on macOS Apple Silicon
        torch.backends.mps.is_available = lambda: False

        from transformers import AutoModelForCausalLM

        # Load moondream2 (only 1.6B params, fast on CPU)
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            revision=REVISION,
            device_map="cpu",  # CPU execution locally
        )
        logger.info(f"dots.ocr (Moondream2) loaded successfully.")

    def run_ocr(self, image: Image.Image) -> list[dict]:
        import torch
        # Ensure MPS is disabled in runtime thread/actor context as well
        torch.backends.mps.is_available = lambda: False

        # moondream2 has a built-in query method
        output_text = self._model.query(image, "Read and transcribe all the text from this image.")["answer"]

        return [
            {
                "text": output_text.strip(),
                "confidence": 1.0,
                "bbox": [],
            }
        ]
