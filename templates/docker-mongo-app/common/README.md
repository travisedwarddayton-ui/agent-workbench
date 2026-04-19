# {{APP_NAME}}

Scaffolded by claude-mini on {{TIMESTAMP}}. Python / Node + MongoDB in Docker.

## Quick start

```bash
make up        # build + run (app + mongo)
make health    # hit /healthz
make logs      # tail both services
make mongo     # mongosh into the db
make down
```

## Endpoints

- `GET  /healthz` → pings mongo, returns `{ok, app, db}`
- `GET  /`        → hint
- `POST /items`   → insert arbitrary JSON
- `GET  /items`   → list (limit query param)

## Ports

- app   → host `{{APP_PORT}}` → container `3000`
- mongo → host `{{MONGO_PORT}}` → container `27017`

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | app container image |
| `docker-compose.yml` | app + mongo 7 with healthcheck |
| `Makefile` | up/down/logs/shell/mongo-cli helpers |
| `app.py` / `app.js` | minimal CRUD on `items` collection |
