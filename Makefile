SHELL := /bin/bash
HOST_IP := $(shell hostname -I | awk '{print $$1}')

.PHONY: help build up down restart logs llama-logs ttyd-logs openclaw-logs shell pull-model clean status urls

help:
	@echo "Agent Workbench — make targets"
	@echo ""
	@echo "  make build         Build the image"
	@echo "  make up            Start the container (detached)"
	@echo "  make down          Stop the container"
	@echo "  make restart       Restart the container"
	@echo "  make logs          Tail supervisord + all services"
	@echo "  make llama-logs    Tail only llama.cpp"
	@echo "  make jupyter-logs  Tail only JupyterLab"
	@echo "  make openclaw-logs Tail only openclaw"
	@echo "  make shell         Drop into a root bash inside the container"
	@echo "  make status        docker ps + health"
	@echo "  make urls          Print LAN URLs"
	@echo "  make pull-model    Force a model re-download"
	@echo "  make clean         Stop and remove container + image"

build:
	docker compose build

up: build
	docker compose up -d
	@echo ""
	@echo "Workbench starting. First boot downloads ~22GB model."
	@echo "Tail with:  make logs"
	@$(MAKE) --no-print-directory urls

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f --tail=200

llama-logs:
	docker exec -it workbench tail -f /var/log/workbench/llama.stderr.log

jupyter-logs:
	docker exec -it workbench tail -f /var/log/workbench/jupyter.stderr.log

openclaw-logs:
	docker exec -it workbench tail -f /var/log/workbench/openclaw.stderr.log

shell:
	docker exec -it workbench bash

status:
	@docker compose ps
	@echo ""
	@docker exec workbench supervisorctl status 2>/dev/null || echo "(container not up)"

urls:
	@echo ""
	@echo "  JupyterLab (notebooks + AI):   http://$(HOST_IP):7681/lab"
	@echo "  LLM OpenAI API:                http://$(HOST_IP):8088/v1"
	@echo "  OpenClaw gateway:              http://$(HOST_IP):18799"
	@echo ""
	@echo "  In a notebook cell:           %%ai openai-chat:qwen3.6-35b-a3b"
	@echo "                                your prompt here"
	@echo "  In a Jupyter terminal tab:    claw          # agentic mode"
	@echo ""

pull-model:
	rm -f models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
	docker compose restart

clean:
	docker compose down -v
	docker image rm workbench:latest 2>/dev/null || true
