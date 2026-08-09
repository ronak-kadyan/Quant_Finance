FROM python:3.11-slim

# System deps: build tools for scientific libs (numpy/scipy/riskfolio all
# compile native extensions), git for wandb's code-lineage hash.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download the local embedding model at build time so container start
# doesn't hit the network and so `--network none` runs still work.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . /app/quant_platform

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    CHROMA_HOST=chroma \
    CHROMA_PORT=8000

WORKDIR /app

CMD ["python", "-m", "quant_platform.pipeline"]
