FROM rust:1.87-slim-bookworm

RUN apt-get update && apt-get install -y \
    git curl bash vim wget \
    findutils coreutils \
    jq python3 \
    tar unzip gzip tmux \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1001 -s /bin/bash sandbox
WORKDIR /workspace
RUN chown sandbox:sandbox /workspace

USER sandbox

# Give the sandbox user its own Cargo home so it can write to the registry
ENV CARGO_HOME=/home/sandbox/.cargo
ENV PATH="/home/sandbox/.cargo/bin:$PATH"

CMD ["/bin/bash"]
