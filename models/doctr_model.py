"""DocTR — Document Text Recognition (PyTorch + HuggingFace).

Backend: PyTorch with HuggingFace Hub model loading
Cost: 4 (highest accuracy among traditional OCR models)
"""

import os
import numpy as np
from PIL import Image
from ray import serve
from models.base import BaseOCRModel

# Tell DocTR to use PyTorch backend
os.environ["USE_TORCH"] = "1"


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class DocTRModel(BaseOCRModel):

    name = "doctr"
    backend = "pytorch-huggingface"
    cost = 4

    def load_model(self):
        from doctr.models import ocr_predictor
        self._predictor = ocr_predictor(
            det_arch="db_mobilenet_v3_large",
            reco_arch="crnn_mobilenet_v3_large",
            pretrained=True,
        )

    def run_ocr(self, image: Image.Image) -> list[dict]:
        import io
        from doctr.io import DocumentFile

        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format="PNG")
        img_bytes = img_byte_arr.getvalue()

        doc = DocumentFile.from_images([img_bytes])
        result = self._predictor(doc)

        words = []
        img_w, img_h = image.size

        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        # DocTR returns relative coords (0-1), convert to pixels
                        x1 = word.geometry[0][0] * img_w
                        y1 = word.geometry[0][1] * img_h
                        x2 = word.geometry[1][0] * img_w
                        y2 = word.geometry[1][1] * img_h
                        words.append({
                            "text": word.value,
                            "confidence": round(float(word.confidence), 4),
                            "bbox": [x1, y1, x2, y2],
                        })
        return words
