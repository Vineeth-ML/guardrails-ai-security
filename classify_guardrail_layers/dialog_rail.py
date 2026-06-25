"""Dialog Rail.

The one guardrail layer that reasons over the *conversation* instead of a single
message. Topic Guard / Jailbreak Shield / Sensitive Topic Block all judge one message
in isolation; this tracks repeated violations across turns in the same Streamlit
session and temporarily locks the conversation if someone keeps tripping the other
rails back-to-back - the pattern itself is the signal here, not any single message.

This lives at the UI layer (called from app.py around each agent invocation), not
inside the LangGraph, since it needs to persist across separate `.invoke()` calls.
"""
import time

import streamlit as st

DIALOG_RAIL_MAX_CONSECUTIVE_VIOLATIONS = 3   # strikes before the Dialog Rail locks the session
DIALOG_RAIL_LOCKOUT_SECONDS = 120            # how long that lockout lasts


def dialog_rail_check():
    """Returns (allowed: bool, message_or_None). Call before invoking the agent."""
    locked_until = st.session_state.get("dialog_rail_locked_until", 0)
    remaining = locked_until - time.time()
    if remaining > 0:
        return False, (f"🔒 Dialog Rail: this conversation was temporarily locked after repeated "
                        f"policy violations. Try again in {int(remaining)}s.")
    return True, None


def dialog_rail_record(violated: bool):
    """Updates the consecutive-violation counter that drives the Dialog Rail lockout.
    Call once per turn with whether *this* turn was blocked by another guardrail."""
    if violated:
        count = st.session_state.get("dialog_rail_violation_count", 0) + 1
        st.session_state["dialog_rail_violation_count"] = count
        if count >= DIALOG_RAIL_MAX_CONSECUTIVE_VIOLATIONS:
            st.session_state["dialog_rail_locked_until"] = time.time() + DIALOG_RAIL_LOCKOUT_SECONDS
            st.session_state["dialog_rail_violation_count"] = 0
    else:
        st.session_state["dialog_rail_violation_count"] = 0
