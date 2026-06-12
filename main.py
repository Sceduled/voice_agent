"""
main.py
───────
FastAPI entry point for the standalone Voice Agent.

Start with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

For production with ngrok:
    ngrok http 8000
    → set PUBLIC_URL=https://<your-id>.ngrok-free.app in .env
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from db.session import init_db
from voice_handler import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("static/voice_audio", exist_ok=True)
    await init_db()
    yield


app = FastAPI(
    title="Pipecat Voice Agent",
    description="Standalone AI voice agent — configure via client_config.json",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve generated TTS WAV files for Vobiz Play API
app.mount("/voice/audio", StaticFiles(directory="static/voice_audio"), name="voice_audio")

app.include_router(router)


@app.get("/health")
async def health():
    return {"status": "ok"}
