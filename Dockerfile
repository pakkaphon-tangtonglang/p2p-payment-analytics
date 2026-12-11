# Model-serving API only. The image holds the serving code and the JSON bundle, not the
# data or the training stack (tests/test_api_image.py keeps the imports inside this set).
#   docker build -t p2p-api .
#   docker run -p 8000:8000 p2p-api      # http://127.0.0.1:8000/docs
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/p2p/__init__.py src/p2p/
COPY src/p2p/ml/__init__.py src/p2p/ml/serving.py src/p2p/ml/
COPY api/ api/
COPY models/serving_bundle.json models/

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
