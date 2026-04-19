APP ?= {{APP_NAME}}
APP_PORT ?= {{APP_PORT}}
MONGO_PORT ?= {{MONGO_PORT}}

.PHONY: up down restart logs shell mongo ps health clean

up:
	docker compose up -d --build
	@echo "  app     : http://localhost:$(APP_PORT)/"
	@echo "  health  : http://localhost:$(APP_PORT)/healthz"
	@echo "  mongo   : mongodb://localhost:$(MONGO_PORT)"

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f --tail=200

shell:
	docker exec -it $(APP)-app bash

mongo:
	docker exec -it $(APP)-mongo mongosh $(APP)

ps:
	docker compose ps

health:
	@curl -sS http://localhost:$(APP_PORT)/healthz | python3 -m json.tool

clean:
	docker compose down -v
