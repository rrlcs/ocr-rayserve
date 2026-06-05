FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency management
RUN pip install uv

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY app.py .
COPY models/ models/
COPY gateway/ gateway/
COPY utils/ utils/
COPY serve_config.yaml .

# Install Python dependencies
RUN uv pip install --system -r pyproject.toml

# Expose Ray Serve port
EXPOSE 8000

# Start Ray Serve
CMD ["serve", "run", "app:app", "--host", "0.0.0.0", "--port", "8000"]
