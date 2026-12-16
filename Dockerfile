FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 FASTEMBED_CACHE_PATH=/opt/fastembed

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Pre-download the embedding model so the container starts offline-ready.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-base-en-v1.5')"

# Secrets are NOT baked in: pass them at run time (docker run --env-file .env ...). .env is in .dockerignore.
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
