"""EasyOCR — PyTorch-based OCR.

Backend: PyTorch (different framework from PaddlePaddle)
Cost: 3 (good for multilingual and scene text)
"""

import numpy as np
from PIL import Image
from ray import serve
from models.base import BaseOCRModel


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class EasyOCRModel(BaseOCRModel):

    name = "easyocr"
    backend = "pytorch"
    cost = 3

    def load_model(self):
        import easyocr
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def run_ocr(self, image: Image.Image) -> list[dict]:
        img_array = np.array(image.convert("RGB"))
        results = self._reader.readtext(img_array)

        words = []
        for bbox_quad, text, conf in results:
            xs = [p[0] for p in bbox_quad]
            ys = [p[1] for p in bbox_quad]
            words.append({
                "text": text.strip(),
                "confidence": round(float(conf), 4),
                "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
            })
        return words
