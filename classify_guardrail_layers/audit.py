"""Audit logging and rate limiting - supporting infrastructure for the guardrail layers."""
import time
import json
import logging
from datetime import datetime, timezone

import streamlit as st

LOGGING_ENABLED = True
AUDIT_LOG_PATH = "audit_log.jsonl"

RATE_LIMIT_MAX_REQUESTS = 10            # requests
RATE_LIMIT_WINDOW_SECONDS = 5 * 60      # per 5 minutes, per session


def check_rate_limit(max_requests: int = RATE_LIMIT_MAX_REQUESTS,
                      window_seconds: int = RATE_LIMIT_WINDOW_SECONDS) -> bool:
    """Simple sliding-window rate limiter, scoped to the user's Streamlit session."""
    now = time.time()
    timestamps = st.session_state.get("request_timestamps", [])
    timestamps = [t for t in timestamps if now - t < window_seconds]
    if len(timestamps) >= max_requests:
        st.session_state["request_timestamps"] = timestamps
        return False
    timestamps.append(now)
    st.session_state["request_timestamps"] = timestamps
    return True


def log_interaction(event: dict):
    """Append a PHI-redacted audit record to a local JSONL log."""
    if not LOGGING_ENABLED:
        return
    event = dict(event)
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    try:
        with open(AUDIT_LOG_PATH, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")
    except Exception as e:
        logging.warning(f"Failed to write audit log: {e}")
