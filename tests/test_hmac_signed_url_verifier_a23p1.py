import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit, urlencode

from repo_ready.hmac_signed_url_verifier_a23p1 import (
    REASON_BAD_SIGNATURE,
    REASON_EXPIRED,
    REASON_MALFORMED_EXPIRATION,
    REASON_MALFORMED_QUERY,
    REASON_MALFORMED_URL,
    REASON_MISSING_EXPIRATION,
    REASON_MISSING_SIGNATURE,
    REASON_VALID,
    SignedUrlError,
    sign_url,
    verify_url,
)

SECRET = b"unit-test-secret"
OTHER_SECRET = b"another-secret"
UTC = timezone.utc
EXPIRES = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
EXP_SECONDS = 1767225600  # 2026-01-01T00:00:00Z
BEFORE = EXPIRES - timedelta(seconds=1)
URL = "https://example.com/reports?b=2&a=1"


def _signed(url: str = URL, secret: bytes = SECRET, expires: datetime = EXPIRES) -> str:
    return sign_url(url, secret, expires)


def _replace_query(url: str, pairs: list[tuple[str, str]]) -> str:
    parts = urlsplit(url)
    query = urlencode(pairs)
    return f"{parts.scheme}://{parts.netloc}{parts.path}?{query}"


def _query_pairs(url: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(url).query, keep_blank_values=True)


class TestSignUrl(unittest.TestCase):
    def test_appends_exp_and_sig_in_sorted_order(self) -> None:
        signed = _signed()
        self.assertEqual(
            _query_pairs(signed)[:3],
            [("a", "1"), ("b", "2"), ("exp", str(EXP_SECONDS))],
        )
        self.assertEqual(_query_pairs(signed)[-1][0], "sig")

    def test_signature_matches_documented_canonical_form(self) -> None:
        message = b"https\nexample.com\n/reports\na=1&b=2&exp=1767225600"
        expected = hmac.new(SECRET, message, hashlib.sha256).hexdigest()
        self.assertEqual(
            _signed(),
            f"https://example.com/reports?a=1&b=2&exp={EXP_SECONDS}&sig={expected}",
        )

    def test_is_deterministic(self) -> None:
        self.assertEqual(_signed(), _signed())

    def test_signature_is_lowercase_hex_sha256_length(self) -> None:
        sig = dict(_query_pairs(_signed()))["sig"]
        self.assertEqual(len(sig), 64)
        self.assertEqual(sig, sig.lower())
        int(sig, 16)

    def test_parameter_order_does_not_change_signature(self) -> None:
        forward = _signed("https://example.com/p?a=1&b=2")
        reverse = _signed("https://example.com/p?b=2&a=1")
        self.assertEqual(forward, reverse)

    def test_fragment_is_preserved_and_not_signed(self) -> None:
        signed = _signed(URL + "#section")
        self.assertTrue(signed.endswith("#section"))
        self.assertEqual(signed.replace("#section", ""), _signed())

    def test_host_case_is_ignored(self) -> None:
        self.assertEqual(
            _signed("https://EXAMPLE.com/p?a=1").split("?")[1],
            _signed("https://example.com/p?a=1").split("?")[1],
        )

    def test_blank_and_percent_encoded_values_round_trip(self) -> None:
        url = "https://example.com/p?empty=&name=a%20b&sym=x%26y%3Dz&uni=%C3%A9"
        signed = _signed(url)
        self.assertTrue(verify_url(signed, SECRET, now=BEFORE).valid)
        self.assertIn(("name", "a b"), _query_pairs(signed))
        self.assertIn(("sym", "x&y=z"), _query_pairs(signed))
        self.assertIn(("uni", "é"), _query_pairs(signed))

    def test_non_utc_expiry_is_converted_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2026, 1, 1, 2, 0, 0, tzinfo=plus_two)
        self.assertEqual(_signed(expires=local), _signed(expires=EXPIRES))

    def test_fractional_seconds_round_down(self) -> None:
        fractional = EXPIRES + timedelta(microseconds=999_999)
        self.assertEqual(_signed(expires=fractional), _signed(expires=EXPIRES))

    def test_rejects_naive_expiry(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url(URL, SECRET, datetime(2026, 1, 1))

    def test_rejects_expiry_before_epoch(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url(URL, SECRET, datetime(1960, 1, 1, tzinfo=UTC))

    def test_rejects_empty_secret(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url(URL, b"", EXPIRES)

    def test_rejects_non_bytes_secret(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(URL, "secret", EXPIRES)  # type: ignore[arg-type]

    def test_rejects_non_string_url(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(None, SECRET, EXPIRES)  # type: ignore[arg-type]

    def test_rejects_non_datetime_expiry(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(URL, SECRET, EXP_SECONDS)  # type: ignore[arg-type]

    def test_rejects_relative_url(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("/reports?a=1", SECRET, EXPIRES)

    def test_rejects_non_http_scheme(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("ftp://example.com/p", SECRET, EXPIRES)

    def test_rejects_url_without_host(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("https:///p?a=1", SECRET, EXPIRES)

    def test_rejects_url_with_credentials(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("https://user:pw@example.com/p", SECRET, EXPIRES)

    def test_rejects_unparseable_url(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("https://[::1/p", SECRET, EXPIRES)

    def test_rejects_url_already_carrying_exp_or_sig(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url("https://example.com/p?exp=1", SECRET, EXPIRES)
        with self.assertRaises(SignedUrlError):
            sign_url("https://example.com/p?sig=abc", SECRET, EXPIRES)


class TestVerifyUrlValid(unittest.TestCase):
    def test_valid_before_expiry(self) -> None:
        result = verify_url(_signed(), SECRET, now=BEFORE)
        self.assertTrue(result.valid)
        self.assertEqual(result.reason, REASON_VALID)
        self.assertEqual(result.expires_at, EXPIRES)

    def test_valid_long_before_expiry(self) -> None:
        now = datetime(2025, 6, 1, tzinfo=UTC)
        self.assertTrue(verify_url(_signed(), SECRET, now=now).valid)

    def test_expires_at_is_timezone_aware_utc(self) -> None:
        result = verify_url(_signed(), SECRET, now=BEFORE)
        self.assertIsNotNone(result.expires_at)
        self.assertEqual(result.expires_at.utcoffset(), timedelta(0))

    def test_now_in_other_timezone_is_compared_correctly(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        before_in_local = BEFORE.astimezone(minus_five)
        self.assertTrue(verify_url(_signed(), SECRET, now=before_in_local).valid)

    def test_defaults_to_current_time(self) -> None:
        far_future = _signed(expires=datetime(2100, 1, 1, tzinfo=UTC))
        far_past = _signed(expires=datetime(2000, 1, 1, tzinfo=UTC))
        self.assertTrue(verify_url(far_future, SECRET).valid)
        self.assertEqual(verify_url(far_past, SECRET).reason, REASON_EXPIRED)

    def test_parameter_order_in_received_url_is_irrelevant(self) -> None:
        signed = _signed()
        pairs = _query_pairs(signed)
        reordered = _replace_query(signed, list(reversed(pairs)))
        self.assertTrue(verify_url(reordered, SECRET, now=BEFORE).valid)

    def test_fragment_does_not_affect_verification(self) -> None:
        self.assertTrue(verify_url(_signed() + "#frag", SECRET, now=BEFORE).valid)

    def test_host_case_does_not_affect_verification(self) -> None:
        upper = _signed().replace("example.com", "EXAMPLE.COM")
        self.assertTrue(verify_url(upper, SECRET, now=BEFORE).valid)

    def test_blank_values_survive_round_trip(self) -> None:
        signed = _signed("https://example.com/p?flag=&x=1")
        self.assertTrue(verify_url(signed, SECRET, now=BEFORE).valid)

    def test_bare_key_without_equals_is_treated_as_blank(self) -> None:
        signed = _signed("https://example.com/p?flag")
        bare = signed.replace("flag=", "flag")
        self.assertTrue(verify_url(bare, SECRET, now=BEFORE).valid)


class TestVerifyUrlExpiry(unittest.TestCase):
    def test_one_second_before_expiry_is_valid(self) -> None:
        self.assertTrue(verify_url(_signed(), SECRET, now=BEFORE).valid)

    def test_exactly_at_expiry_is_expired(self) -> None:
        result = verify_url(_signed(), SECRET, now=EXPIRES)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, REASON_EXPIRED)
        self.assertEqual(result.expires_at, EXPIRES)

    def test_after_expiry_is_expired(self) -> None:
        later = EXPIRES + timedelta(days=1)
        self.assertEqual(verify_url(_signed(), SECRET, now=later).reason, REASON_EXPIRED)

    def test_expired_url_with_bad_signature_reports_signature(self) -> None:
        tampered = _signed().replace("a=1", "a=9")
        later = EXPIRES + timedelta(days=1)
        self.assertEqual(verify_url(tampered, SECRET, now=later).reason, REASON_BAD_SIGNATURE)

    def test_expiry_is_checked_against_utc_instant(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        just_after_in_local = (EXPIRES + timedelta(seconds=1)).astimezone(plus_two)
        self.assertEqual(
            verify_url(_signed(), SECRET, now=just_after_in_local).reason, REASON_EXPIRED
        )

    def test_rejects_naive_now(self) -> None:
        with self.assertRaises(SignedUrlError):
            verify_url(_signed(), SECRET, now=datetime(2025, 1, 1))


class TestVerifyUrlTampering(unittest.TestCase):
    def test_changed_parameter_value_is_bad_signature(self) -> None:
        tampered = _signed().replace("a=1", "a=2")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_added_parameter_is_bad_signature(self) -> None:
        tampered = _signed() + "&extra=1"
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_removed_parameter_is_bad_signature(self) -> None:
        pairs = [pair for pair in _query_pairs(_signed()) if pair[0] != "a"]
        tampered = _replace_query(_signed(), pairs)
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_extended_expiry_is_bad_signature(self) -> None:
        later_exp = str(EXP_SECONDS + 86400)
        tampered = _signed().replace(f"exp={EXP_SECONDS}", f"exp={later_exp}")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_changed_path_is_bad_signature(self) -> None:
        tampered = _signed().replace("/reports", "/admin")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_changed_host_is_bad_signature(self) -> None:
        tampered = _signed().replace("example.com", "evil.example")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_changed_scheme_is_bad_signature(self) -> None:
        tampered = _signed().replace("https://", "http://")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_wrong_secret_is_bad_signature(self) -> None:
        result = verify_url(_signed(), OTHER_SECRET, now=BEFORE)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)
        self.assertEqual(result.expires_at, EXPIRES)

    def test_truncated_signature_is_bad_signature(self) -> None:
        signed = _signed()
        tampered = signed[: -8]
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_uppercase_signature_is_bad_signature(self) -> None:
        signed = _signed()
        sig = dict(_query_pairs(signed))["sig"]
        tampered = signed.replace(f"sig={sig}", f"sig={sig.upper()}")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_non_ascii_signature_is_bad_signature(self) -> None:
        tampered = _signed().replace("sig=", "sig=é")
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_empty_signature_is_bad_signature(self) -> None:
        tampered = _signed().split("&sig=")[0] + "&sig="
        self.assertEqual(verify_url(tampered, SECRET, now=BEFORE).reason, REASON_BAD_SIGNATURE)

    def test_signature_from_other_url_is_bad_signature(self) -> None:
        other_sig = dict(_query_pairs(_signed("https://example.com/other?a=1&b=2")))["sig"]
        base = _signed().split("&sig=")[0]
        self.assertEqual(
            verify_url(f"{base}&sig={other_sig}", SECRET, now=BEFORE).reason,
            REASON_BAD_SIGNATURE,
        )


class TestVerifyUrlMalformed(unittest.TestCase):
    def test_missing_signature(self) -> None:
        url = f"https://example.com/reports?a=1&exp={EXP_SECONDS}"
        result = verify_url(url, SECRET, now=BEFORE)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, REASON_MISSING_SIGNATURE)
        self.assertIsNone(result.expires_at)

    def test_missing_expiration(self) -> None:
        url = "https://example.com/reports?a=1&sig=" + "0" * 64
        result = verify_url(url, SECRET, now=BEFORE)
        self.assertEqual(result.reason, REASON_MISSING_EXPIRATION)
        self.assertIsNone(result.expires_at)

    def test_no_query_at_all(self) -> None:
        result = verify_url("https://example.com/reports", SECRET, now=BEFORE)
        self.assertEqual(result.reason, REASON_MISSING_SIGNATURE)

    def test_duplicate_signature_is_malformed_query(self) -> None:
        signed = _signed()
        url = signed + "&sig=" + "0" * 64
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_QUERY)

    def test_duplicate_expiration_is_malformed_query(self) -> None:
        url = _signed() + f"&exp={EXP_SECONDS}"
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_QUERY)

    def test_non_numeric_expiration(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", "exp=tomorrow")
        result = verify_url(url, SECRET, now=BEFORE)
        self.assertEqual(result.reason, REASON_MALFORMED_EXPIRATION)
        self.assertIsNone(result.expires_at)

    def test_negative_expiration(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", "exp=-1")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_EXPIRATION)

    def test_fractional_expiration(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", f"exp={EXP_SECONDS}.5")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_EXPIRATION)

    def test_empty_expiration(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", "exp=")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_EXPIRATION)

    def test_overlong_expiration_is_malformed(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", "exp=" + "9" * 40)
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_EXPIRATION)

    def test_expiration_beyond_supported_range_is_malformed(self) -> None:
        url = _signed().replace(f"exp={EXP_SECONDS}", "exp=999999999999")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_EXPIRATION)

    def test_relative_url_is_malformed(self) -> None:
        result = verify_url("/reports?a=1&exp=1&sig=00", SECRET, now=BEFORE)
        self.assertEqual(result.reason, REASON_MALFORMED_URL)
        self.assertIsNone(result.expires_at)

    def test_non_http_scheme_is_malformed(self) -> None:
        url = _signed().replace("https://", "javascript://")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_URL)

    def test_credentials_in_url_are_malformed(self) -> None:
        url = _signed().replace("https://", "https://user@")
        self.assertEqual(verify_url(url, SECRET, now=BEFORE).reason, REASON_MALFORMED_URL)

    def test_unparseable_url_is_malformed(self) -> None:
        self.assertEqual(
            verify_url("https://[::1/p?sig=00&exp=1", SECRET, now=BEFORE).reason,
            REASON_MALFORMED_URL,
        )


class TestVerifyUrlInputErrors(unittest.TestCase):
    def test_rejects_empty_secret(self) -> None:
        with self.assertRaises(SignedUrlError):
            verify_url(_signed(), b"", now=BEFORE)

    def test_rejects_non_bytes_secret(self) -> None:
        with self.assertRaises(TypeError):
            verify_url(_signed(), "secret", now=BEFORE)  # type: ignore[arg-type]

    def test_rejects_non_string_url(self) -> None:
        with self.assertRaises(TypeError):
            verify_url(None, SECRET, now=BEFORE)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
