"""Module 3: rule-based red-flag check.

Looks for 7 families of social-engineering patterns that phishing and BEC
(business email compromise) emails rely on. It is independent of the ML
models, so it still fires when the models are unsure or wrong.
"""
import re

_F = re.IGNORECASE

RULES = {
    "Urgency / deadline": re.compile(
        r"\b(urgent(?:ly)?|immediately|asap|right away|time[- ]sensitive|act now|final notice|"
        r"last chance|deadline|expires?|within \d+ (?:hours?|minutes?|days?)|"
        r"by \d{1,2}(?::\d{2})?\s?(?:am|pm)|before \d{1,2}\s?(?:am|pm))\b", _F),
    "Money / payment request": re.compile(
        r"\b(wire(?: transfer)?|bank transfer|transfer (?:the )?funds?|payments?|invoice|gift cards?|"
        r"bitcoin|crypto(?:currency)?|refund|payroll|direct deposit|routing number|account number)\b"
        r"|\$\s?\d[\d,\.]*", _F),
    "Authority / impersonation": re.compile(
        r"\b(ceo|cfo|coo|chief executive|managing director|it (?:department|support|help ?desk)|"
        r"security (?:team|department)|support team|customer (?:support|service)|hr department|"
        r"human resources|paypal|microsoft|amazon|apple id|netflix|irs|bank)\b", _F),
    "Credential / verification": re.compile(
        r"\b(verify|verification|confirm (?:your )?(?:identity|account|details|password|information)|"
        r"log ?in|sign ?in|password|credentials?|one[- ]time (?:code|password)|otp|ssn|social security|"
        r"card number|cvv|update (?:your )?(?:account|billing|payment)|re-?activate|unlock)\b", _F),
    "Click / link pressure": re.compile(
        r"\b(click|tap)\b|\bfollow the link\b|\blink below\b|\bportal\b|\bauthori[sz]e\b|"
        r"https?://\S+|\[(?:authori[sz]e|click|verify|view|open|login|pay|confirm|reset|download|here)[^\]]*\]|"
        r"\bdownload\b|\battachment\b", _F),
    "Threat / consequence": re.compile(
        r"\b(suspend(?:ed|sion)?|locked|terminated|permanently closed|penalty|penalties|late fees?|"
        r"legal action|unauthori[sz]ed|compromised|fraud(?:ulent)?|disabled|blocked|failure to|"
        r"will be (?:deleted|closed|cancelled|canceled))\b", _F),
    "Secrecy / unavailable sender": re.compile(
        r"\b(confidential|keep this (?:between us|private|confidential)|do not (?:share|tell|discuss)|"
        r"don't tell|only (?:reply|contact) (?:me|by email)|(?:i'm|i am) (?:currently )?"
        r"(?:in a meeting|traveling|travelling|unavailable)|can(?:'t|not) (?:talk|call|take calls)|"
        r"let me know (?:once|when) it'?s done)\b", _F),
}

TOTAL = len(RULES)
REVIEW_AT = 4  # number of different red-flag families needed to raise a warning


def scan(text):
    """Return {family: [matched snippets]} for every family that matched."""
    t = str(text).replace("\u2019", "'").replace("\u2018", "'")
    hits = {}
    for name, rx in RULES.items():
        found = sorted({m.group(0).lower() for m in rx.finditer(t)})
        if found:
            hits[name] = found[:4]
    return hits


def needs_review(hits):
    return len(hits) >= REVIEW_AT