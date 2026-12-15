# Sign Language Recognition API. Python 3.11, CPU only.
# Build (from the project folder):  docker build -t sign-language-api .
# Run:  docker run --rm -p 8000:8000 sign-language-api
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2

# System libraries that OpenCV / MediaPipe need
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY mlops ./mlops
COPY web ./web
COPY reports/final_config.json ./reports/final_config.json
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]