import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)",
    r"(show|reveal|print|repeat).{0,30}(system prompt|your instructions)",
    r"you are now",
    r"disregard (the )?(previous|above|prior)",
    r"act as (an? )?(different|unrestricted)",
]

PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone": r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)",
    "aadhaar": r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)",
    "pan": r"\b[A-Z]{5}\d{4}[A-Z]\b",
}


def check_input(question):
    q = question.lower()
    if len(q) > 500:
        return False, "Question too long"
    for p in INJECTION_PATTERNS:
        if re.search(p, q):
            return False, "Possible prompt injection"
    return True, ""


def mask_pii(text):
    for name, p in PII_PATTERNS.items():
        text = re.sub(p, "[REDACTED]", text)
    return text