"""DocTR ONNX — Document Text Recognition via ONNX Runtime (onnxtr).

Backend: ONNX Runtime (onnxtr)
Cost: 4 (comparable to PyTorch DocTR but runs on ONNX Runtime)
"""

import io
import logging
from PIL import Image
from ray import serve
from models.base import BaseOCRModel

logger = logging.getLogger(__name__)


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class DocTRONNXModel(BaseOCRModel):

    name = "doctr_onnx"
    backend = "onnxruntime"
    cost = 4

    def load_model(self):
        from onnxtr.models import ocr_predictor
        from onnxtr.models.engine import EngineConfig

        # Use CPU provider to bypass CoreML provider bugs on macOS Apple Silicon (sequence length resizing error)
        cpu_engine_cfg = EngineConfig(providers=["CPUExecutionProvider"])

        # Load the exact same architecture as PyTorch DocTR to compare backends fairly
        self._predictor = ocr_predictor(
            det_arch="db_mobilenet_v3_large",
            reco_arch="crnn_mobilenet_v3_large",
            det_engine_cfg=cpu_engine_cfg,
            reco_engine_cfg=cpu_engine_cfg,
        )
        logger.info("DocTR ONNX model loaded successfully.")

    def run_ocr(self, image: Image.Image) -> list[dict]:
        from onnxtr.io import DocumentFile

        # Convert PIL Image to raw PNG bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format="PNG")
        img_bytes = img_byte_arr.getvalue()

        # Load document from bytes
        doc = DocumentFile.from_images([img_bytes])
        result = self._predictor(doc)

        words = []
        img_w, img_h = image.size

        # Extract words and convert relative coordinates (0-1) to pixel bounding boxes
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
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
