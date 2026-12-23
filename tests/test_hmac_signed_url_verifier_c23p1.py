from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

from repo_ready.hmac_signed_url_verifier_c23p1 import (
    EXPIRES_PARAM,
    SIGNATURE_PARAM,
    sign_url,
    verify_signed_url,
)

KEY = b"test-secret-key"
BASE = "https://example.com/download/file.zip"
ISSUED = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
EXPIRES = ISSUED + timedelta(hours=1)
BEFORE = EXPIRES - timedelta(seconds=1)


def _params(url: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(url).query, keep_blank_values=True)


def _with_params(url: str, pairs: list[tuple[str, str]]) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(pairs), ""))


def _signed(url: str = BASE, key: bytes = KEY, expires: datetime = EXPIRES) -> str:
    return sign_url(url, key, expires)


# --- sign_url: happy paths -------------------------------------------------


def test_sign_appends_exp_and_sig() -> None:
    signed = _signed()
    params = dict(_params(signed))
    assert params[EXPIRES_PARAM] == str(int(EXPIRES.timestamp()))
    assert len(params[SIGNATURE_PARAM]) == 64
    assert all(c in "0123456789abcdef" for c in params[SIGNATURE_PARAM])


def test_sign_keeps_existing_params_and_path() -> None:
    signed = _signed(BASE + "?b=2&a=1")
    parts = urlsplit(signed)
    assert parts.scheme == "https"
    assert parts.netloc == "example.com"
    assert parts.path == "/download/file.zip"
    names = [n for n, _ in _params(signed)]
    assert {"a", "b", EXPIRES_PARAM, SIGNATURE_PARAM} == set(names)
    assert dict(_params(signed))["a"] == "1"


def test_sign_is_deterministic() -> None:
    assert _signed(BASE + "?x=1") == _signed(BASE + "?x=1")


def test_sign_signature_is_independent_of_input_param_order() -> None:
    sig_ab = dict(_params(_signed(BASE + "?a=1&b=2")))[SIGNATURE_PARAM]
    sig_ba = dict(_params(_signed(BASE + "?b=2&a=1")))[SIGNATURE_PARAM]
    assert sig_ab == sig_ba


def test_sign_normalises_expiry_to_utc() -> None:
    other = timezone(timedelta(hours=5))
    local = EXPIRES.astimezone(other)
    assert _signed(expires=local) == _signed(expires=EXPIRES)


def test_sign_truncates_subsecond_expiry() -> None:
    with_micro = EXPIRES.replace(microsecond=999_000)
    assert dict(_params(_signed(expires=with_micro)))[EXPIRES_PARAM] == str(
        int(EXPIRES.timestamp())
    )


def test_sign_accepts_epoch_zero() -> None:
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    signed = sign_url(BASE, KEY, epoch)
    assert dict(_params(signed))[EXPIRES_PARAM] == "0"


def test_sign_preserves_blank_values() -> None:
    signed = _signed(BASE + "?flag=&x=1")
    assert ("flag", "") in _params(signed)


def test_sign_encodes_special_characters_round_trip() -> None:
    url = BASE + "?name=a%20b%26c&q=%C3%A9"
    signed = _signed(url)
    assert ("name", "a b&c") in _params(signed)
    assert verify_signed_url(signed, KEY, now=ISSUED)


# --- sign_url: invalid input ----------------------------------------------


def test_sign_rejects_non_str_url() -> None:
    with pytest.raises(TypeError):
        sign_url(123, KEY, EXPIRES)  # type: ignore[arg-type]


def test_sign_rejects_str_key() -> None:
    with pytest.raises(TypeError):
        sign_url(BASE, "key", EXPIRES)  # type: ignore[arg-type]


def test_sign_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        sign_url(BASE, b"", EXPIRES)


def test_sign_rejects_non_datetime_expiry() -> None:
    with pytest.raises(TypeError):
        sign_url(BASE, KEY, 1_800_000_000)  # type: ignore[arg-type]


def test_sign_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError):
        sign_url(BASE, KEY, datetime(2026, 1, 1, 12, 0, 0))


def test_sign_rejects_expiry_before_epoch() -> None:
    before = datetime(1969, 12, 31, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        sign_url(BASE, KEY, before)


def test_sign_rejects_fragment() -> None:
    with pytest.raises(ValueError):
        sign_url(BASE + "#frag", KEY, EXPIRES)


@pytest.mark.parametrize("name", [EXPIRES_PARAM, SIGNATURE_PARAM])
def test_sign_rejects_reserved_param_already_present(name: str) -> None:
    with pytest.raises(ValueError):
        sign_url(BASE + f"?{name}=1", KEY, EXPIRES)


# --- verify_signed_url: happy paths ---------------------------------------


def test_verify_valid_url_before_expiry() -> None:
    assert verify_signed_url(_signed(), KEY, now=ISSUED) is True


def test_verify_valid_with_query_params() -> None:
    signed = _signed(BASE + "?user=42&scope=read")
    assert verify_signed_url(signed, KEY, now=ISSUED) is True


def test_verify_one_second_before_expiry_is_valid() -> None:
    assert verify_signed_url(_signed(), KEY, now=BEFORE) is True


def test_verify_default_now_uses_clock_and_rejects_long_expired() -> None:
    past = datetime(2000, 1, 1, tzinfo=timezone.utc)
    assert verify_signed_url(_signed(expires=past), KEY) is False


def test_verify_default_now_accepts_far_future() -> None:
    future = datetime(2999, 1, 1, tzinfo=timezone.utc)
    assert verify_signed_url(_signed(expires=future), KEY) is True


def test_verify_accepts_reordered_params() -> None:
    signed = _signed(BASE + "?a=1&b=2")
    pairs = _params(signed)
    reordered = _with_params(BASE, list(reversed(pairs)))
    assert verify_signed_url(reordered, KEY, now=ISSUED) is True


def test_verify_accepts_timezone_aware_now_in_other_zone() -> None:
    other = timezone(timedelta(hours=-3))
    assert verify_signed_url(_signed(), KEY, now=ISSUED.astimezone(other)) is True


# --- verify_signed_url: rejection paths -----------------------------------


def test_verify_rejects_at_exact_expiry() -> None:
    assert verify_signed_url(_signed(), KEY, now=EXPIRES) is False


def test_verify_rejects_after_expiry() -> None:
    assert verify_signed_url(_signed(), KEY, now=EXPIRES + timedelta(days=1)) is False


def test_verify_rejects_wrong_key() -> None:
    assert verify_signed_url(_signed(), b"other-key", now=ISSUED) is False


def test_verify_rejects_tampered_path() -> None:
    signed = _signed().replace("file.zip", "other.zip")
    assert verify_signed_url(signed, KEY, now=ISSUED) is False


def test_verify_rejects_tampered_host() -> None:
    signed = _signed().replace("example.com", "evil.com")
    assert verify_signed_url(signed, KEY, now=ISSUED) is False


def test_verify_rejects_changed_scheme() -> None:
    signed = _signed().replace("https://", "http://")
    assert verify_signed_url(signed, KEY, now=ISSUED) is False


def test_verify_rejects_added_param() -> None:
    signed = _signed(BASE + "?a=1")
    tampered = _with_params(signed, _params(signed) + [("admin", "1")])
    assert verify_signed_url(tampered, KEY, now=ISSUED) is False


def test_verify_rejects_removed_param() -> None:
    signed = _signed(BASE + "?a=1&b=2")
    tampered = _with_params(signed, [p for p in _params(signed) if p[0] != "b"])
    assert verify_signed_url(tampered, KEY, now=ISSUED) is False


def test_verify_rejects_changed_param_value() -> None:
    signed = _signed(BASE + "?a=1")
    tampered = _signed_value_swap(signed, "a", "2")
    assert verify_signed_url(tampered, KEY, now=ISSUED) is False


def _signed_value_swap(url: str, name: str, value: str) -> str:
    pairs = [(n, value if n == name else v) for n, v in _params(url)]
    return _with_params(url, pairs)


def test_verify_rejects_extended_expiry() -> None:
    signed = _signed()
    later = str(int((EXPIRES + timedelta(days=30)).timestamp()))
    tampered = _with_params(
        signed,
        [(n, later if n == EXPIRES_PARAM else v) for n, v in _params(signed)],
    )
    assert verify_signed_url(tampered, KEY, now=ISSUED) is False


def test_verify_rejects_missing_signature() -> None:
    signed = _signed()
    pairs = [p for p in _params(signed) if p[0] != SIGNATURE_PARAM]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_missing_expiry() -> None:
    signed = _signed()
    pairs = [p for p in _params(signed) if p[0] != EXPIRES_PARAM]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_duplicate_signature() -> None:
    signed = _signed()
    sig = dict(_params(signed))[SIGNATURE_PARAM]
    assert (
        verify_signed_url(signed + f"&{SIGNATURE_PARAM}={sig}", KEY, now=ISSUED)
        is False
    )


def test_verify_rejects_duplicate_expiry() -> None:
    signed = _signed()
    assert (
        verify_signed_url(signed + f"&{EXPIRES_PARAM}=1", KEY, now=ISSUED) is False
    )


@pytest.mark.parametrize("bad", ["", "-1", "+1", "1.5", "abc", " 1", "1e9", "١٢"])
def test_verify_rejects_non_decimal_expiry(bad: str) -> None:
    signed = _signed()
    pairs = [(n, bad if n == EXPIRES_PARAM else v) for n, v in _params(signed)]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_non_hex_or_short_signature() -> None:
    signed = _signed()
    pairs = [(n, "abc" if n == SIGNATURE_PARAM else v) for n, v in _params(signed)]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_non_ascii_signature_without_raising() -> None:
    signed = _signed()
    pairs = [(n, "é" * 64 if n == SIGNATURE_PARAM else v) for n, v in _params(signed)]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_empty_signature() -> None:
    signed = _signed()
    pairs = [(n, "" if n == SIGNATURE_PARAM else v) for n, v in _params(signed)]
    assert verify_signed_url(_with_params(BASE, pairs), KEY, now=ISSUED) is False


def test_verify_rejects_fragment() -> None:
    assert verify_signed_url(_signed() + "#x", KEY, now=ISSUED) is False


def test_verify_unsigned_url_is_rejected() -> None:
    assert verify_signed_url(BASE + "?a=1", KEY, now=ISSUED) is False


# --- verify_signed_url: invalid arguments ---------------------------------


def test_verify_rejects_non_str_url() -> None:
    with pytest.raises(TypeError):
        verify_signed_url(None, KEY, now=ISSUED)  # type: ignore[arg-type]


def test_verify_rejects_str_key() -> None:
    with pytest.raises(TypeError):
        verify_signed_url(_signed(), "key", now=ISSUED)  # type: ignore[arg-type]


def test_verify_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        verify_signed_url(_signed(), b"", now=ISSUED)


def test_verify_rejects_naive_now() -> None:
    with pytest.raises(ValueError):
        verify_signed_url(_signed(), KEY, now=datetime(2026, 1, 1, 12, 0, 0))


def test_verify_rejects_non_datetime_now() -> None:
    with pytest.raises(TypeError):
        verify_signed_url(_signed(), KEY, now=1)  # type: ignore[arg-type]


def test_round_trip_multiple_keys_and_values() -> None:
    for key in (b"k", b"\x00\xff" * 16):
        url = BASE + "?x=%26&y=&z=0"
        assert verify_signed_url(sign_url(url, key, EXPIRES), key, now=ISSUED)
