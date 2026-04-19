"""{{APP_NAME}} — scaffolded by claude-mini. Python + FastAPI + MongoDB."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient


MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongo:27017")
MONGO_DB = os.getenv("MONGO_DB", "{{APP_NAME}}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.mongo = AsyncIOMotorClient(MONGO_URI)
    app.state.db = app.state.mongo[MONGO_DB]
    await app.state.db.command("ping")
    yield
    app.state.mongo.close()


app = FastAPI(title="{{APP_NAME}}", lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    await app.state.db.command("ping")
    return {"ok": True, "app": "{{APP_NAME}}", "db": MONGO_DB}


@app.get("/")
async def root():
    return {"app": "{{APP_NAME}}", "hint": "POST /items  |  GET /items"}


@app.post("/items")
async def create_item(item: dict):
    r = await app.state.db.items.insert_one(item)
    return {"id": str(r.inserted_id)}


@app.get("/items")
async def list_items(limit: int = 50):
    cur = app.state.db.items.find().limit(limit)
    return [{**doc, "_id": str(doc["_id"])} async for doc in cur]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=3000, log_level="info")
