# Agent Arena: atajos locales. Todo corre a $0 (replay, sintético u Ollama local).
# Uso: make demo   (UI en http://127.0.0.1:8000, Ctrl+C para detener)

PORT ?= 8000
CASSETTE ?= $(firstword $(wildcard cassettes/demo.json) cassettes/smoke-reservas-001.json)
LEADERBOARD ?= demo/export/leaderboard.json
ACE ?= demo/export/ace.json
UV_RUN ?= uv run
# Las corridas grabadas con Ollama en CPU tardan minutos: el replay las acelera x40.
SPEED ?= 40

.PHONY: help demo demo-docker demo-ollama record video test check

help:
	@echo "make demo         UI local en replay de corridas reales grabadas (sin red ni gasto)"
	@echo "make demo-docker  lo mismo dentro de Docker (docker compose)"
	@echo "make demo-ollama  UI + Ollama local para correr modelos en vivo, gratis"
	@echo "make record       regraba la demo completa con Ollama (arena demo record)"
	@echo "make video        regenera docs/media/demo.{mp4,gif} y las capturas"
	@echo "make check        lint + typecheck + tests"

demo:
	@echo "Agent Arena en http://127.0.0.1:$(PORT)  (replay x$(SPEED) de $(CASSETTE); Ctrl+C para detener)"
	ARENA_REPLAY_SPEED=$(SPEED) $(UV_RUN) arena web --port $(PORT) --store runs/web --cassette $(CASSETTE) --leaderboard $(LEADERBOARD) --ace $(ACE) --mode replay

demo-docker:
	docker compose -f infra/docker-compose.yml up --build

demo-ollama:
	$(UV_RUN) arena web --port $(PORT) --store runs/web --cassette $(CASSETTE) --leaderboard $(LEADERBOARD) --ace $(ACE) --mode ollama

record:
	$(UV_RUN) arena demo record --mode ollama

video:
	$(UV_RUN) python scripts/record-demo.py --cassette $(CASSETTE) --leaderboard $(LEADERBOARD) --ace $(ACE)

test:
	$(UV_RUN) pytest

check:
	$(UV_RUN) ruff check .
	$(UV_RUN) ruff format --check .
	$(UV_RUN) pyright
	$(UV_RUN) pytest
