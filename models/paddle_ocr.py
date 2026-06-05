"""PaddleOCR — PaddlePaddle deep learning framework.

Backend: PaddlePaddle (completely different framework from PyTorch)
Cost: 2 (good balance of speed and accuracy, great for tables/forms)
"""

import numpy as np
from PIL import Image
from ray import serve
from models.base import BaseOCRModel


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class PaddleOCRModel(BaseOCRModel):

    name = "paddleocr"
    backend = "paddlepaddle"
    cost = 2

    def load_model(self):
        from paddleocr import PaddleOCR
        self._ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=False)

    def run_ocr(self, image: Image.Image) -> list[dict]:
        img_array = np.array(image.convert("RGB"))
        result = self._ocr.ocr(img_array, cls=True)

        words = []
        if result and result[0]:
            for line in result[0]:
                bbox_quad = line[0]  # 4-point polygon
                text, conf = line[1]
                # Convert quad to axis-aligned box
                xs = [p[0] for p in bbox_quad]
                ys = [p[1] for p in bbox_quad]
                words.append({
                    "text": text.strip(),
                    "confidence": round(float(conf), 4),
                    "bbox": [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                })
        return words
