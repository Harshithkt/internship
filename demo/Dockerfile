# Build from the repository root:  docker build -f demo/Dockerfile -t note-check .
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY demo/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY paper_pipeline.py /app/paper_pipeline.py
COPY demo/server.py demo/corruptions.py /app/
COPY demo/site /app/site
COPY demo/samples /app/samples
COPY demo/weights /app/weights

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
