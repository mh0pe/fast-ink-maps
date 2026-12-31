# Optional GPU stage (`docker build --target cuda -t fast-ink-maps:cuda .`)
FROM nvidia/cuda:13.4.3-devel-ubuntu24.04 AS cuda

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        fonts-dejavu-core \
        g++ \
        git \
        libglib2.0-0 \
        libgomp1 \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN git config --system --add safe.directory /app \
    && g++ -O2 -std=c++17 -ffp-contract=off -fopenmp -fPIC -shared \
        cut_on_card/cut_cpu.cpp -o /usr/local/lib/libcut_cpu.so \
    && nvcc -O2 -std=c++17 -fmad=false -cudart shared -arch=compute_80 \
        -Xcompiler -fPIC -shared cut_on_card/cut.cu -o /usr/local/lib/libcut_cuda.so \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        numpy pytest pytest-cov Pillow opencv-python-headless

CMD ["python3", "-m", "pytest", "-q", "tests"]

# Default lightweight CPU verification stage (`docker build -t fast-ink-maps:ci .`)
FROM python:3.12-slim AS cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        fonts-dejavu-core \
        g++ \
        git \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN git config --system --add safe.directory /app \
    && g++ -O2 -std=c++17 -ffp-contract=off -fopenmp -fPIC -shared \
        cut_on_card/cut_cpu.cpp -o /usr/local/lib/libcut_cpu.so \
    && pip install --no-cache-dir \
        numpy pytest pytest-cov Pillow opencv-python-headless

CMD ["pytest", "-q", "tests"]
