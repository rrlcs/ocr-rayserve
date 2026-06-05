"""Ray Serve app entry point.

Start with:  serve run app:app
"""

from models.tesseract_ocr import TesseractOCR
from models.paddle_ocr import PaddleOCRModel
from models.easyocr_model import EasyOCRModel
from models.doctr_model import DocTRModel
from models.doctr_onnx import DocTRONNXModel
from models.dotsocr_model import DotsOCRModel
from gateway.router import OCRGateway

# Bind each model as a Ray Serve deployment
tesseract = TesseractOCR.bind()
paddleocr = PaddleOCRModel.bind()
easyocr = EasyOCRModel.bind()
doctr = DocTRModel.bind()
doctr_onnx = DocTRONNXModel.bind()
dotsocr = DotsOCRModel.bind()

# Bind the gateway with all model handles
app = OCRGateway.bind(tesseract, paddleocr, easyocr, doctr, doctr_onnx, dotsocr)
