FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./

# Install into .venv
RUN uv sync --frozen --no-dev --no-install-project

# Install mcp into the same .venv
RUN uv pip install mcp langchain-mcp-adapters

# Point Python to the venv
ENV PATH=/app/.venv/bin:$PATH
ENV VIRTUAL_ENV=/app/.venv

# Download BGE embedding model into image at build time (~1.3GB)
# This means containers start instantly — no download on first run
ENV HF_HOME=/model-cache
ENV TRANSFORMERS_CACHE=/model-cache
ENV SENTENCE_TRANSFORMERS_HOME=/model-cache

RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-large-en-v1.5', cache_folder='/model-cache'); \
print('BGE model baked into image.')"

COPY . .

ENV MALLOC_ARENA_MAX=2
ENV PYTHONMALLOC=malloc
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8001 8002 8501
