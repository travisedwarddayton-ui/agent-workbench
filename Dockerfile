# syntax=docker/dockerfile:1.7

#──────────────────────────────────────────────────────────────────────────────
# Stage 1: build claw-code (Rust) from ultraworkers/claw-code
#──────────────────────────────────────────────────────────────────────────────
FROM rust:1-bookworm AS claw-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        git pkg-config libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 https://github.com/ultraworkers/claw-code.git
WORKDIR /build/claw-code/rust
RUN cargo build --workspace --release

#──────────────────────────────────────────────────────────────────────────────
# Stage 2: final image, based on llama.cpp server-cuda
# Pinned to a specific build so rebuilds are deterministic. Bump this
# when we actively want a newer llama.cpp with tested tool-call behavior.
#──────────────────────────────────────────────────────────────────────────────
FROM ghcr.io/ggml-org/llama.cpp:server-cuda-b8864

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    NODE_VERSION=24 \
    PATH=/usr/local/node/bin:/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git jq tini supervisor \
        python3 python3-venv python3-pip \
        build-essential pkg-config libssl-dev \
        vim nano less tmux htop \
        gosu sudo openssh-client \
        lsof psmisc \
    && rm -rf /var/lib/apt/lists/*

# Node 24 (for openclaw)
RUN curl -fsSL https://nodejs.org/dist/latest-v24.x/ \
      | grep -oE 'node-v24\.[0-9.]+-linux-x64\.tar\.xz' | head -1 > /tmp/node.name \
    && NODE_TARBALL=$(cat /tmp/node.name) \
    && curl -fsSL "https://nodejs.org/dist/latest-v24.x/${NODE_TARBALL}" -o /tmp/node.tar.xz \
    && mkdir -p /usr/local/node \
    && tar -xJf /tmp/node.tar.xz -C /usr/local/node --strip-components=1 \
    && rm /tmp/node.tar.xz /tmp/node.name \
    && node --version && npm --version

# ttyd static binary (web terminal → 7681)
RUN curl -fsSL https://github.com/tsl0922/ttyd/releases/latest/download/ttyd.x86_64 \
      -o /usr/local/bin/ttyd \
    && chmod +x /usr/local/bin/ttyd \
    && ttyd --version

# Python venv: model downloader + JupyterLab + jupyter-ai (points at local Qwen)
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip wheel \
    && /opt/venv/bin/pip install --no-cache-dir \
        "huggingface_hub[cli,hf_transfer]" \
        "openai" \
        "jupyterlab>=4.2" \
        "jupyter-ai[all]>=2.28" \
        "langchain-openai" \
        "ipykernel" \
        "ipywidgets" \
        "pandas" \
        "matplotlib" \
        "numpy" \
        "requests" \
        "httpx" \
        "fastapi" \
        "uvicorn[standard]" \
        "fastmcp>=2.0" \
        "mcp" \
        "paramiko" \
        "falkordb>=1.0" \
        "duckdb>=1.1" \
    && /opt/venv/bin/python -m ipykernel install --sys-prefix --name workbench --display-name "Workbench (Qwen3.6)"

# OpenClaw (global npm install)
RUN npm install -g openclaw@latest \
    && openclaw --version || true

# claw-code binary from stage 1
COPY --from=claw-builder /build/claw-code/rust/target/release/claw /usr/local/bin/claw
RUN chmod +x /usr/local/bin/claw

# Non-root user (matches host uid 1000). Base image may already ship a user
# at that UID (e.g. 'ubuntu') — reclaim it rather than adding a new one.
ARG USER_UID=1000
ARG USER_GID=1000
RUN set -eux; \
    if existing=$(getent passwd ${USER_UID} | cut -d: -f1) && [ -n "$existing" ]; then \
        if [ "$existing" != "workbench" ]; then \
            usermod -l workbench -d /home/workbench -m "$existing"; \
            current_gid=$(id -g workbench); \
            if existing_grp=$(getent group ${USER_GID} | cut -d: -f1) && [ "$existing_grp" != "workbench" ]; then \
                groupmod -n workbench "$existing_grp"; \
            fi; \
        fi; \
        usermod -s /bin/bash workbench; \
    else \
        groupadd -g ${USER_GID} workbench; \
        useradd -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash workbench; \
    fi; \
    echo "workbench ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/workbench

# Configs
COPY supervisord.conf /etc/supervisor/supervisord.conf
COPY entrypoint.sh    /usr/local/bin/entrypoint.sh
COPY claw-launch.sh   /usr/local/bin/claw-launch.sh
COPY config/          /opt/workbench-defaults/config/
COPY workspace/claude-mini/PERSONA.md /opt/workbench-defaults/PERSONA.md
COPY mem-mcp/         /opt/mem-mcp/
COPY oma-mcp/         /opt/oma-mcp/
COPY templates/       /opt/templates/
COPY thinking-proxy/  /opt/thinking-proxy/
COPY ssh-mcp/         /opt/ssh-mcp/
COPY webui-gatekeeper/ /opt/webui-gatekeeper/
RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/claw-launch.sh \
    && mkdir -p /etc/jupyter \
    && cp /opt/workbench-defaults/config/jupyter_server_config.py /etc/jupyter/jupyter_server_config.py \
    && cd /opt/oma-mcp && /usr/local/node/bin/npm install --omit=dev --no-audit --no-fund

# Volumes (bind-mounted from host)
RUN mkdir -p /models /workspace /home/workbench/.claw /home/workbench/.openclaw /var/log/workbench \
    && chown -R workbench:workbench /workspace /home/workbench /var/log/workbench

VOLUME ["/models", "/workspace"]

EXPOSE 7681 8080 8081 8765 8766 18789

ENV HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/models/.hf-cache \
    MODEL_REPO=unsloth/Qwen3.6-27B-GGUF \
    MODEL_FILE=Qwen3.6-27B-Q4_K_M.gguf \
    EMBED_REPO=gaianet/jina-embeddings-v2-base-code-GGUF \
    EMBED_FILE=jina-embeddings-v2-base-code-Q8_0.gguf \
    EMBED_DIM=768 \
    LLAMA_HOST=0.0.0.0 \
    LLAMA_PORT=8080 \
    LLAMA_CTX=131072 \
    LLAMA_NGL=99 \
    LLAMA_EMBED_PORT=8081 \
    OPENAI_BASE_URL=http://127.0.0.1:8080/v1 \
    OPENAI_API_KEY=sk-local-workbench \
    ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
    ANTHROPIC_API_KEY=sk-ant-local-workbench \
    FALKORDB_HOST=falkordb \
    FALKORDB_PORT=6379 \
    FALKORDB_GRAPH=workbench_memory \
    DUCKDB_PATH=/var/lib/workbench/duckdb/ledger.db \
    EMBED_BASE_URL=http://127.0.0.1:8081/v1 \
    EMBED_MODEL=jina-code-v2 \
    MEM_MCP_PORT=8765 \
    OMA_MCP_PORT=8766 \
    OMA_WORKDIR=/workspace \
    OMA_DEFAULT_MODEL=qwen3.6-35b-a3b

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["/usr/bin/supervisord", "-c", "/etc/supervisor/supervisord.conf"]
