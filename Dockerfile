FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Tesseract з українською мовою (baseline) і бібліотеки для OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-ukr tesseract-ocr-eng libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch під CUDA 13.0 (RTX 50xx), далі решта залежностей
COPY requirements.txt .
RUN pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130 \
    && pip install -r requirements.txt "psycopg[binary]"

COPY aidocs ./aidocs
COPY erp ./erp
RUN mkdir -p /app/erp/data /app/erp/uploads

# моделі (Qwen2.5-VL-3B, LoRA-адаптер, tessdata) монтуються томом у /app/models
ENV DATABASE_URL=sqlite:////app/erp/data/erp.db \
    TESSERACT_CMD=tesseract

EXPOSE 8000
CMD ["uvicorn", "erp.app:app", "--host", "0.0.0.0", "--port", "8000"]
