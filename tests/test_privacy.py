import random

from cascade.privacy import (CloudPermission, PrivacyPolicy, _make_iban, _make_tckn, detect_pii, iban_valid,
                             inject_pii, redact, tckn_valid)


def test_tckn_checksum():
    assert tckn_valid("10000000146")
    assert not tckn_valid("10000000147")      # wrong last digit
    assert not tckn_valid("01234567890")      # leading zero
    assert not tckn_valid("1234567890")       # 10 digits


def test_iban_checksum():
    assert iban_valid("TR33 0006 1005 1978 6457 8413 26")
    assert not iban_valid("TR34 0006 1005 1978 6457 8413 26")


def test_generated_values_are_valid():
    rng = random.Random(1)
    for _ in range(200):
        assert tckn_valid(_make_tckn(rng))
        assert iban_valid(_make_iban(rng))


def test_detects_every_injected_kind():
    rng = random.Random(7)
    base = "hükümet yeni ekonomi paketini açıkladı " * 20
    seen = set()
    for _ in range(400):
        text, kind = inject_pii(base, rng)
        kinds = {f.kind for f in detect_pii(text)}
        assert kind in kinds, text
        seen.add(kind)
    assert seen == {"tckn", "iban", "phone", "email"}


def test_no_false_positive_on_plain_numbers():
    text = "ihracat 2012 yılında 152 milyar dolar oldu nüfus 76667864 kişi 12345678901 rakamı geçersiz"
    assert detect_pii(text) == []


def test_redact_replaces_spans():
    text = "bilgi için 0532 111 22 33 veya okur@ornek.com.tr adresine yazın"
    out = redact(text)
    assert "0532" not in out and "@" not in out
    assert "[PHONE]" in out and "[EMAIL]" in out


def test_policy_modes():
    pii = "tc kimlik no 10000000146 ile başvurdu"
    clean = "galatasaray maçı kazandı"
    assert PrivacyPolicy().decide(clean).permission == CloudPermission.ALLOW
    d = PrivacyPolicy().decide(pii)
    assert d.permission == CloudPermission.DENY and d.cloud_text is None and d.pii_kinds == ["tckn"]
    r = PrivacyPolicy(on_pii="redact").decide(pii)
    assert r.permission == CloudPermission.REDACTED and "10000000146" not in r.cloud_text
    assert PrivacyPolicy(cloud_enabled=False).decide(clean).permission == CloudPermission.DENY
