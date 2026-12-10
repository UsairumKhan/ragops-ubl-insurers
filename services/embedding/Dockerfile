FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/root/.cache/fastembed

COPY services/embedding/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download embedding models into image so replicas start fast with zero cold-start network lag
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG SPARSE_MODEL=Qdrant/bm25
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; TextEmbedding('${EMBEDDING_MODEL}'); SparseTextEmbedding('${SPARSE_MODEL}')"

COPY shared /app/shared
COPY services/embedding/main.py /app/main.py

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
