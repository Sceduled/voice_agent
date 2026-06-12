"""
config.py
─────────
All settings read from .env or environment variables.
Copy .env.example → .env and fill in your API keys.
"""
from __future__ import annotations

import json
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ────────────────────────────────────────────────────────────────────
    PUBLIC_URL: str = ""          # https://your-ngrok-or-domain.com (no trailing /)
    DEBUG: bool = False

    # ── Database ───────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./voice_agent.db"

    # ── LLM ────────────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = ""

    # ── STT ────────────────────────────────────────────────────────────────────
    DEEPGRAM_API_KEY: str = ""

    # ── TTS ────────────────────────────────────────────────────────────────────
    ELEVENLABS_API_KEY: str = ""
    SARVAM_API_KEY: str = ""
    CARTESIA_API_KEY: str = ""
    AZURE_SPEECH_KEY: str = ""
    AZURE_SPEECH_REGION: str = "eastus"

    # ── Vobiz (call provider) ──────────────────────────────────────────────────
    VOBIZ_AUTH_ID: str = ""
    VOBIZ_AUTH_TOKEN: str = ""
    VOBIZ_PHONE_NUMBER: str = ""   # E.164, e.g. +919876543210 (your Vobiz number)

    # ── Business ───────────────────────────────────────────────────────────────
    SALES_AGENT_PHONE: str = ""    # Phone to transfer calls to
    PROPERTY_LOCATION_ADDRESS: str = ""
    PROPERTY_LOCATION_URL: str = ""
    VISIT_SLOTS: str = '["Monday 10am", "Tuesday 3pm", "Saturday 11am"]'

    @property
    def visit_slots_list(self) -> List[str]:
        try:
            return json.loads(self.VISIT_SLOTS)
        except Exception:
            return ["Monday 10am", "Tuesday 3pm", "Saturday 11am"]


settings = Settings()
