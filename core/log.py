"""Structured logging (structlog). JSON in production, pretty console locally."""

from __future__ import annotations

import logging
import os

import structlog

from core.config import get_settings

_configured = False


def configure_logging() -> None:
    global _configured
    if _configured:
        return
    s = get_settings()
    level = getattr(logging, s.log_level.upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(message)s")
    renderer = (
        structlog.processors.JSONRenderer()
        if s.log_json
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
    )
    # LangSmith tracing is controlled by LANGSMITH_TRACING / LANGSMITH_API_KEY env vars,
    # which LangChain reads directly. Make the flag explicit so it is off unless asked for.
    if not s.langsmith_tracing:
        os.environ.setdefault("LANGSMITH_TRACING", "false")
    _configured = True


def get_logger(name: str = "ragdemo") -> structlog.stdlib.BoundLogger:
    configure_logging()
    return structlog.get_logger(name)
