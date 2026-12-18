# Sign Language Recognition API. Python 3.11, CPU only.
# Build (from the project folder):  docker build -t sign-language-api .
# Run:  docker run --rm -p 127.0.0.1:8000:8000 sign-language-api
FROM ghcr.io/astral-sh/uv:0.13.0 AS uvtool
FROM tensorflow/tensorflow:2.22.0@sha256:87c2a786ec1bd759e3c034ab2d5ab0411e5877d375e878af036660f4a5c23433

WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2

# System libraries that OpenCV / MediaPipe need
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    printf '%s\n' 'deb [by-hash=force] https://archive.ubuntu.com/ubuntu jammy main' \
        'deb [by-hash=force] https://archive.ubuntu.com/ubuntu jammy-updates main' \
        'deb [by-hash=force] https://security.ubuntu.com/ubuntu jammy-security main' > /tmp/opencv.list \
    && apt-get -o Dir::Etc::sourcelist=/tmp/opencv.list -o Dir::Etc::sourceparts=- \
        -o Acquire::https::Timeout=30 -o Acquire::Retries=3 update \
    && apt-get -o Dir::Etc::sourcelist=/tmp/opencv.list -o Dir::Etc::sourceparts=- \
        -o Acquire::https::Timeout=30 -o Acquire::Retries=3 install -y --no-install-recommends libgl1 libegl1 libgles2 \
    && rm /tmp/opencv.list

COPY requirements.txt .
# The base image already provides the versioned CPU TensorFlow distribution.
RUN --mount=from=uvtool,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --python python3.11 --link-mode copy -c requirements.txt \
        tensorflow-cpu==2.22.0 fastapi mediapipe pandas python-multipart uvicorn \
    && uv pip check --system --python python3.11

COPY src ./src
COPY api ./api
COPY mlops ./mlops
COPY web ./web
COPY reports/final_config.json ./reports/final_config.json
COPY models ./models
RUN python3.11 -c "from src.landmarks import ensure_model; ensure_model()"

EXPOSE 8000
CMD ["python3.11", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
