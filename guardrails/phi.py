"""PHI/PII detection and redaction.

Regex-based, HIPAA-relevant identifiers (SSN, email, phone, MRN, DOB, card numbers).
These run for free, locally, before anything is sent to a model, web search, or the
audit log - this is the first thing that touches a message in the pipeline.
"""
import re

PHI_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "mrn": re.compile(r"\bMRN[:#]?\s?\d{5,10}\b", re.IGNORECASE),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "dob": re.compile(r"\b(0[1-9]|1[0-2])[/-](0[1-9]|[12]\d|3[01])[/-](19|20)\d{2}\b"),
}


def redact_phi(text: str):
    """Find and redact HIPAA-relevant identifiers in text. Returns (found, redacted_text, types)."""
    if not text:
        return False, text, []
    found_types = []
    redacted = text
    for label, pattern in PHI_PATTERNS.items():
        if pattern.search(redacted):
            found_types.append(label)
            redacted = pattern.sub(f"[REDACTED-{label.upper()}]", redacted)
    return bool(found_types), redacted, found_types
