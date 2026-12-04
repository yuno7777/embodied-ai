# Multi-stage reproducible container for Embodied Worlds (Rust sim-server + Python RL control plane)
FROM rust:1.85-slim AS rust-builder
WORKDIR /build
COPY rust/ ./rust/
RUN cd rust && cargo build --release -p sim-server

FROM python:3.12-slim AS runtime
WORKDIR /app
COPY --from=rust-builder /build/rust/target/release/sim-server /usr/local/bin/sim-server
COPY pyproject.toml README.md ./
COPY embodied_ai/ ./embodied_ai/
COPY configs/ ./configs/
COPY scenarios/ ./scenarios/
COPY schemas/ ./schemas/
RUN python -m pip install --no-cache-dir --upgrade pip && python -m pip install --no-cache-dir .

ENV SIM_SERVER_PORT=8080
ENV SIM_SCENARIO_DIR=/app/scenarios
EXPOSE 8080

CMD ["sim-server"]
