import os
import io
import numpy as np
import pytesseract
from PIL import Image
from ray import serve
from starlette.requests import Request

# 1. TESSERACT MODEL
@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0.5})
class TesseractModel:
    def predict(self, image: Image.Image) -> str:
        print("Tesseract is processing the image...")
        text = pytesseract.image_to_string(image)
        return text.strip()

# 2. DOCTR MODEL (PyTorch Engine)
@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class DocTRModel:
    def __init__(self):
        # Tell DocTR to use PyTorch
        os.environ["USE_TORCH"] = "1"
        from doctr.models import ocr_predictor
        # Load the model weights into memory when the server starts
        self.predictor = ocr_predictor(pretrained=True)

    def predict(self, image: Image.Image) -> str:
        import io
        print("DocTR is processing the image...")
        from doctr.io import DocumentFile
        
        # DocTR expects raw image bytes (not a numpy array or PIL image)
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_bytes = img_byte_arr.getvalue()
        
        doc = DocumentFile.from_images([img_bytes])
        result = self.predictor(doc)
        
        # Extract the text from the DocTR result structure
        text = ""
        for page in result.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        text += word.value + " "
                    text += "\n"
        return text.strip()

# 3. GATEWAY
@serve.deployment(num_replicas=1)
class Gateway:
    # Now we accept TWO handles
    def __init__(self, tesseract_handle, doctr_handle):
        self.tesseract = tesseract_handle
        self.doctr = doctr_handle

    async def __call__(self, request: Request):
        form = await request.form()
        file = form.get("file")
        model_choice = form.get("model", "tesseract")  # Read which model user wants
        
        file_bytes = await file.read()
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        
        # ROUTING LOGIC: Call the requested model engine!
        if model_choice == "doctr":
            result_ref = await self.doctr.predict.remote(image)
        else:
            result_ref = await self.tesseract.predict.remote(image)
            
        return {
            "model_used": model_choice,
            "extracted_text": result_ref
        }

# 4. BIND EVERYTHING
tesseract_node = TesseractModel.bind()
doctr_node = DocTRModel.bind()

# Pass both nodes into the gateway
app = Gateway.bind(tesseract_node, doctr_node)
