"""Image and PDF loading utilities."""

import io
from PIL import Image


def load_image(file_bytes: bytes, content_type: str = "image/png") -> list[Image.Image]:
    """Load image(s) from bytes. Supports images and PDFs."""

    if content_type == "application/pdf" or file_bytes[:5] == b"%PDF-":
        return _load_pdf(file_bytes)
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        return [_resize(img)]


def _load_pdf(data: bytes, max_pages: int = 5) -> list[Image.Image]:
    """Render PDF pages to images."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=data, filetype="pdf")
    images = []
    for i in range(min(len(doc), max_pages)):
        page = doc[i]
        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(_resize(img))
    doc.close()
    return images


def _resize(img: Image.Image, max_dim: int = 4096) -> Image.Image:
    """Resize if too large."""
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return img
    scale = max_dim / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
