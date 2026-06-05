"""Tesseract OCR — C++ engine via pytesseract.

Backend: Tesseract C++ (not a deep learning framework)
Cost: 1 (cheapest, fastest for clean text)
"""

import pytesseract
from PIL import Image
from ray import serve
from models.base import BaseOCRModel


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0.5})
class TesseractOCR(BaseOCRModel):

    name = "tesseract"
    backend = "tesseract-cpp"
    cost = 1

    def load_model(self):
        # Just verify tesseract is installed
        pytesseract.get_tesseract_version()

    def run_ocr(self, image: Image.Image) -> list[dict]:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = []
        for i in range(len(data["text"])):
            text = data["text"][i].strip()
            conf = int(data["conf"][i])
            if not text or conf < 0:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            words.append({
                "text": text,
                "confidence": conf / 100.0,
                "bbox": [x, y, x + w, y + h],
            })
        return words
