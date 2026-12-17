"""Data-privacy policy, applied before and independently of model confidence.

Detectors are deterministic and validated (checksums), so a policy decision can
be audited and unit-tested. The policy answers one question: may this request
leave the machine, and if so in what form?
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

_TCKN = re.compile(r"(?<!\d)([1-9]\d{10})(?!\d)")
_IBAN = re.compile(r"\bTR\s?\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# Turkish mobile numbers: 05xx xxx xx xx, +90 5xx ..., 5xxxxxxxxx
_PHONE = re.compile(
    r"(?<!\d)(?:\+?90[\s-]?|0)?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
)


def tckn_valid(s: str) -> bool:
    """Turkish national id checksum (11 digits, first non-zero)."""
    if len(s) != 11 or not s.isdigit() or s[0] == "0":
        return False
    d = [int(c) for c in s]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    d11 = sum(d[:10]) % 10
    return d[9] == d10 and d[10] == d11


def iban_valid(s: str) -> bool:
    s = s.replace(" ", "").upper()
    if not re.fullmatch(r"TR\d{24}", s):
        return False
    rearranged = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in rearranged)
    return int(num) % 97 == 1


@dataclass
class Finding:
    kind: str
    span: tuple[int, int]


def detect_pii(text: str) -> list[Finding]:
    found: list[Finding] = []
    for m in _IBAN.finditer(text):
        if iban_valid(m.group(0)):
            found.append(Finding("iban", m.span()))
    taken = [f.span for f in found]

    def free(span):
        return all(span[1] <= a or span[0] >= b for a, b in taken)

    for m in _TCKN.finditer(text):
        if tckn_valid(m.group(1)) and free(m.span()):
            found.append(Finding("tckn", m.span()))
    taken = [f.span for f in found]
    for m in _EMAIL.finditer(text):
        found.append(Finding("email", m.span()))
    for m in _PHONE.finditer(text):
        if free(m.span()):
            found.append(Finding("phone", m.span()))
    return sorted(found, key=lambda f: f.span)


def redact(text: str, findings: list[Finding] | None = None) -> str:
    findings = detect_pii(text) if findings is None else findings
    out, last = [], 0
    for f in sorted(findings, key=lambda f: f.span):
        out.append(text[last : f.span[0]])
        out.append(f"[{f.kind.upper()}]")
        last = f.span[1]
    out.append(text[last:])
    return "".join(out)


class CloudPermission(str, Enum):
    ALLOW = "allow"          # text may be sent as is
    REDACTED = "redacted"    # only the redacted text may be sent
    DENY = "deny"            # nothing may be sent


@dataclass
class PolicyDecision:
    permission: CloudPermission
    pii_kinds: list[str] = field(default_factory=list)
    cloud_text: str | None = None   # what may leave the machine (None when denied)


@dataclass
class PrivacyPolicy:
    """`on_pii`: what to do when PII is found -> "deny" (default) or "redact".

    `cloud_enabled=False` models a tenant that forbids any external call.
    """
    on_pii: str = "deny"
    cloud_enabled: bool = True

    def decide(self, text: str) -> PolicyDecision:
        if not self.cloud_enabled:
            return PolicyDecision(CloudPermission.DENY)
        findings = detect_pii(text)
        kinds = sorted({f.kind for f in findings})
        if not findings:
            return PolicyDecision(CloudPermission.ALLOW, [], text)
        if self.on_pii == "redact":
            return PolicyDecision(CloudPermission.REDACTED, kinds, redact(text, findings))
        return PolicyDecision(CloudPermission.DENY, kinds)


# ---------------------------------------------------------------------------
# Synthetic PII for the privacy stress test (never real people's data).
def _make_tckn(rng) -> str:
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    d.append(d10)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def _make_iban(rng) -> str:
    bban = "".join(str(rng.randint(0, 9)) for _ in range(22))
    num = int("".join(str(int(c, 36)) for c in bban + "TR00"))
    check = 98 - num % 97
    raw = f"TR{check:02d}{bban}"
    return " ".join(raw[i : i + 4] for i in range(0, len(raw), 4))


def synthetic_pii(rng) -> tuple[str, str]:
    kind = rng.choice(["tckn", "iban", "phone", "email"])
    if kind == "tckn":
        return kind, f"tc kimlik no {_make_tckn(rng)}"
    if kind == "iban":
        return kind, f"iban {_make_iban(rng)}"
    if kind == "phone":
        return kind, f"telefon 05{rng.randint(30, 59)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
    return kind, f"e-posta okur{rng.randint(1000, 9999)}@ornek.com.tr"


def inject_pii(text: str, rng, max_pos_words: int = 120) -> tuple[str, str]:
    """Insert one synthetic PII phrase inside the part of the text the models see."""
    words = text.split()
    pos = rng.randint(0, min(len(words), max_pos_words))
    kind, phrase = synthetic_pii(rng)
    return " ".join(words[:pos] + [phrase] + words[pos:]), kind
