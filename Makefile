.PHONY: setup dev dev-rust run-release benchmark-runtime test test-rust test-python test-frontend benchmark-local format lint lint-python typecheck

SIM_SERVER_URL ?= http://127.0.0.1:8080

setup:
	python -m pip install -e ".[dev]"

dev: dev-rust

run-release:
	cd rust && cargo run --locked --release -p sim-server

benchmark-runtime:
	python -m scripts.benchmark_runtime --server-url $(SIM_SERVER_URL)

dev-rust:
	cd rust && cargo run -p sim-server

test: test-python test-rust test-frontend

test-rust:
	cd rust && cargo test --workspace

test-python:
	python -m pytest -q

test-frontend:
	npm run lint --prefix frontend/observer
	npm exec --prefix frontend/observer -- tsc --noEmit -p frontend/observer/tsconfig.json
	npm run test --prefix frontend/observer
	npm run build --prefix frontend/observer

benchmark-local:
	python -m embodied_ai.cli benchmark --runs 10 --seed-start 1000 --server-url $(SIM_SERVER_URL)

format:
	ruff format embodied_ai tests
	cd rust && cargo fmt

lint-python:
	ruff check embodied_ai tests

typecheck:
	mypy embodied_ai

lint: lint-python typecheck
	cd rust && cargo clippy --all-targets --all-features
