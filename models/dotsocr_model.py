"""dots.ocr — Vision-Language Model for document parsing.

Backend: HuggingFace Transformers (VLM-based, end-to-end)
Cost: 5 (most expensive — 1.7B parameter LLM, highest capability)

This model is fundamentally different from the others:
- Traditional OCR (Tesseract/PaddleOCR/EasyOCR/DocTR): detect text regions → recognize characters
- dots.ocr: uses a Vision-Language Model to understand the ENTIRE document in one pass

It can parse tables, formulas, charts, and understands layout/reading order.
Recommended to serve via vLLM in production for better throughput.
"""

import logging
from PIL import Image
from ray import serve
from models.base import BaseOCRModel

logger = logging.getLogger(__name__)

MODEL_ID = "rednote-hilab/dots.ocr1.5-stage2"


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 2})
class DotsOCRModel(BaseOCRModel):

    name = "dotsocr"
    backend = "transformers-vlm"
    cost = 5

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        # Use float32 on CPU (no bfloat16 without GPU)
        # Use "sdpa" attention (flash_attention_2 requires CUDA)
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        self._processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
        )
        logger.info(f"dots.ocr loaded ({MODEL_ID})")

    def run_ocr(self, image: Image.Image) -> list[dict]:
        import torch
        from qwen_vl_utils import process_vision_info

        # Build the chat message with the image
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Parse all text from this document."},
                ],
            }
        ]

        # Process inputs
        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)

        inputs = self._processor(
            text=[text_prompt],
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )

        # Generate
        with torch.no_grad():
            generated_ids = self._model.generate(**inputs, max_new_tokens=2048)

        # Decode — skip the input tokens to get only the generated response
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True
        )[0]

        # dots.ocr returns full text (not word-level bboxes like traditional OCR)
        # We return it as a single "word" entry with the full parsed text
        return [
            {
                "text": output_text.strip(),
                "confidence": 1.0,  # VLM doesn't give per-word confidence
                "bbox": [],
            }
        ]
