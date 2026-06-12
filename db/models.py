"""
db/models.py
────────────
Single CallLog table — stores everything about each voice call.
No Lead/CRM model needed; context is free-form JSON passed at trigger time.
"""
from __future__ import annotations

import uuid as _uuid

from sqlalchemy import Column, DateTime, JSON, String, Text, func
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class CallLog(Base):
    __tablename__ = "call_logs"

    id          = Column(String, primary_key=True, default=lambda: str(_uuid.uuid4()))
    call_uuid   = Column(String, unique=True, nullable=False, index=True)
    phone       = Column(String, nullable=False, index=True)
    lead_name   = Column(String, default="")
    context     = Column(JSON, default=dict)     # arbitrary dict passed at trigger time
    transcript  = Column(JSON, default=list)     # [{role, text, ts}, ...]
    summary     = Column(Text, default="")
    outcome     = Column(String, default="")     # qualified / visit_scheduled / partial / etc.
    stt_provider= Column(String, default="")
    tts_provider= Column(String, default="")
    llm_model   = Column(String, default="")
    direction   = Column(String, default="inbound")   # inbound / outbound
    created_at  = Column(DateTime(timezone=True), server_default=func.now())
    ended_at    = Column(DateTime(timezone=True), nullable=True)
