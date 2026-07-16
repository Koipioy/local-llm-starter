# syntax=docker/dockerfile:1

FROM debian:bookworm-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /src/llama.cpp

WORKDIR /src/llama.cpp

RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=ON \
    && cmake --build build -j"$(nproc)" --target llama-server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libcurl4 \
    libgomp1 \
    python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/llama.cpp/build/bin/ /opt/llama/bin/

WORKDIR /app
COPY core/ /app/core/
COPY modules/ /app/modules/
COPY docker/llama/entrypoint.sh /entrypoint.sh
COPY docker/llama/healthcheck.sh /healthcheck.sh
RUN chmod +x /entrypoint.sh /healthcheck.sh

ENV LD_LIBRARY_PATH=/opt/llama/bin \
    PATH=/opt/llama/bin:${PATH} \
    LLAMA_MODELS_ROOT=/models \
    LLAMA_PORT=8080 \
    LLAMA_NGL=0

EXPOSE 8080 8081

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=30 \
    CMD /healthcheck.sh

ENTRYPOINT ["/entrypoint.sh"]
