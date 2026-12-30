# Build from the repo root on a connected linux/amd64 builder.
FROM rust:1.97.0-trixie AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
    opam pkg-config libzstd-dev libgmp-dev libffi-dev libev-dev libssl-dev \
    zlib1g-dev python3 patch binutils util-linux procps unzip rsync bubblewrap \
    && rm -rf /var/lib/apt/lists/*
ENV HOME=/home/proof APEIRON_PROOF_CACHE=/home/proof/cache
RUN useradd -m -u 1000 proof \
    && mkdir -p "$RUSTUP_HOME"/tmp "$RUSTUP_HOME"/downloads "$RUSTUP_HOME"/update-hashes \
    && chown proof:proof "$RUSTUP_HOME" "$CARGO_HOME" "$RUSTUP_HOME"/toolchains \
        "$RUSTUP_HOME"/update-hashes "$RUSTUP_HOME"/tmp "$RUSTUP_HOME"/downloads "$RUSTUP_HOME"/settings.toml
USER proof
ENV PATH=/home/proof/.elan/bin:$PATH
WORKDIR /home/proof
RUN curl -fsSL -o elan.tgz https://github.com/leanprover/elan/releases/download/v4.2.3/elan-x86_64-unknown-linux-gnu.tar.gz \
    && echo 'df0b2b3a439961ffcbb3985214365ffe40f49bc871df04dff268c7d8e21ca8b2  elan.tgz' | sha256sum -c - \
    && tar -xzf elan.tgz && ./elan-init -y --default-toolchain none && rm elan-init elan.tgz
FROM base AS workspace
RUN mkdir -p derive fold-abi nous/wasm
COPY --chown=proof:proof Cargo.toml Cargo.lock ./
COPY --chown=proof:proof derive/Cargo.toml derive/
COPY --chown=proof:proof fold-abi/Cargo.toml fold-abi/
COPY --chown=proof:proof nous/Cargo.toml nous/
COPY --chown=proof:proof nous/wasm/Cargo.toml nous/wasm/
RUN set -e; for dir in . derive fold-abi nous nous/wasm; do mkdir -p "$dir/src"; touch "$dir/src/lib.rs"; done; \
    cargo fetch --locked --target x86_64-unknown-linux-gnu

FROM base AS build
RUN mkdir -p proof/corpus tools/cloud-proof
COPY --chown=proof:proof tools/cloud-proof/run tools/cloud-proof/run
COPY --chown=proof:proof proof/ proof/
RUN APEIRON_ISOLATED_BUILD=1 tools/cloud-proof/run prepare \
    && rm -rf cache/*/build cache/*/opam cache/archives .cache/mathlib
FROM base
COPY --from=build --chown=proof:proof /usr/local/rustup/ /usr/local/rustup/
COPY --from=build --chown=proof:proof /usr/local/cargo/ /usr/local/cargo/
COPY --from=workspace --chown=proof:proof /usr/local/cargo/registry/ /usr/local/cargo/registry/
COPY --from=build --chown=proof:proof /home/proof/.elan/ /home/proof/.elan/
COPY --from=build --chown=proof:proof /home/proof/cache/ /home/proof/cache/
WORKDIR /work
CMD ["tools/cloud-proof/run", "verify"]
