FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF / building wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY .env.example .env

ENV USE_OLLAMA=false \
    LOG_LEVEL=INFO \
    CHUNK_SIZE=500 \
    CHUNK_OVERLAP=50 \
    TOP_K=5

EXPOSE 8000

CMD ["python", "app/main.py"]
