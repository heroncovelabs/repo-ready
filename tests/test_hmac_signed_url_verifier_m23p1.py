"""Tests for repo_ready.hmac_signed_url_verifier_m23p1."""

from __future__ import annotations

import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit

from repo_ready.hmac_signed_url_verifier_m23p1 import (
    VerificationResult,
    sign_url,
    verify_signed_url,
)

SECRET = "s3cret"
BASE = "https://example.com/files/report.pdf"
EXPIRY = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
EXPIRY_SECONDS = 1893499200  # 2030-01-01T12:00:00Z
BEFORE = EXPIRY - timedelta(seconds=1)


def _reference_sig(url: str, secret: str, pairs: list[tuple[str, str]]) -> str:
    """Independent HMAC reference: scheme, netloc, path and sorted query."""
    parts = urlsplit(url)
    query = "&".join(f"{k}={v}" for k, v in sorted(pairs))
    payload = f"{parts.scheme}://{parts.netloc}{parts.path}?{query}"
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


class TestSignUrl(unittest.TestCase):
    def test_exact_signed_url(self) -> None:
        signed = sign_url(BASE, SECRET, EXPIRY)
        expected_sig = _reference_sig(
            BASE, SECRET, [("exp", str(EXPIRY_SECONDS))]
        )
        self.assertEqual(
            signed,
            f"{BASE}?exp={EXPIRY_SECONDS}&sig={expected_sig}",
        )

    def test_signature_is_64_lowercase_hex(self) -> None:
        sig = dict(parse_qsl(urlsplit(sign_url(BASE, SECRET, EXPIRY)).query))["sig"]
        self.assertEqual(len(sig), 64)
        self.assertEqual(sig, sig.lower())
        int(sig, 16)

    def test_existing_query_is_sorted_with_expiry(self) -> None:
        signed = sign_url(BASE + "?b=2&a=1", SECRET, EXPIRY)
        query = urlsplit(signed).query
        names = [name for name, _ in parse_qsl(query)]
        self.assertEqual(names, ["a", "b", "exp", "sig"])

    def test_signing_is_deterministic(self) -> None:
        self.assertEqual(
            sign_url(BASE, SECRET, EXPIRY), sign_url(BASE, SECRET, EXPIRY)
        )

    def test_non_utc_expiry_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2030, 1, 1, 14, 0, 0, tzinfo=plus_two)
        self.assertEqual(
            sign_url(BASE, SECRET, local), sign_url(BASE, SECRET, EXPIRY)
        )

    def test_bytes_secret_matches_equivalent_text(self) -> None:
        self.assertEqual(
            sign_url(BASE, b"s3cret", EXPIRY), sign_url(BASE, SECRET, EXPIRY)
        )

    def test_reserved_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_url(BASE + "?sig=abc", SECRET, EXPIRY)
        with self.assertRaises(ValueError):
            sign_url(BASE + "?exp=1", SECRET, EXPIRY)

    def test_fragment_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_url(BASE + "#top", SECRET, EXPIRY)

    def test_invalid_url_inputs(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(None, SECRET, EXPIRY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sign_url("   ", SECRET, EXPIRY)

    def test_invalid_secret_inputs(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(BASE, 12, EXPIRY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sign_url(BASE, "", EXPIRY)
        with self.assertRaises(ValueError):
            sign_url(BASE, b"", EXPIRY)

    def test_invalid_expiry_inputs(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(BASE, SECRET, 1893499200)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sign_url(BASE, SECRET, datetime(2030, 1, 1))
        with self.assertRaises(ValueError):
            sign_url(BASE, SECRET, EXPIRY.replace(microsecond=5))


class TestVerifyUrl(unittest.TestCase):
    def setUp(self) -> None:
        self.signed = sign_url(BASE, SECRET, EXPIRY)

    def test_valid_before_expiry(self) -> None:
        result = verify_signed_url(self.signed, SECRET, BEFORE)
        self.assertEqual(result, VerificationResult(True, "ok"))

    def test_expiry_instant_is_expired(self) -> None:
        result = verify_signed_url(self.signed, SECRET, EXPIRY)
        self.assertEqual(result, VerificationResult(False, "expired"))

    def test_long_after_expiry_is_expired(self) -> None:
        later = EXPIRY + timedelta(days=3)
        self.assertEqual(
            verify_signed_url(self.signed, SECRET, later).reason, "expired"
        )

    def test_now_is_compared_in_utc(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        same_instant_local = EXPIRY.astimezone(minus_five)
        self.assertEqual(
            verify_signed_url(self.signed, SECRET, same_instant_local).reason,
            "expired",
        )
        just_before = (EXPIRY - timedelta(seconds=1)).astimezone(minus_five)
        self.assertTrue(verify_signed_url(self.signed, SECRET, just_before).valid)

    def test_wrong_secret_is_bad_signature(self) -> None:
        result = verify_signed_url(self.signed, "other", BEFORE)
        self.assertEqual(result, VerificationResult(False, "bad_signature"))

    def test_tampered_path_is_bad_signature(self) -> None:
        tampered = self.signed.replace("report.pdf", "secret.pdf")
        self.assertEqual(
            verify_signed_url(tampered, SECRET, BEFORE).reason, "bad_signature"
        )

    def test_tampered_expiry_is_bad_signature(self) -> None:
        tampered = self.signed.replace(
            f"exp={EXPIRY_SECONDS}", f"exp={EXPIRY_SECONDS + 3600}"
        )
        self.assertEqual(
            verify_signed_url(tampered, SECRET, BEFORE).reason, "bad_signature"
        )

    def test_added_parameter_is_bad_signature(self) -> None:
        tampered = self.signed + "&role=admin"
        self.assertEqual(
            verify_signed_url(tampered, SECRET, BEFORE).reason, "bad_signature"
        )

    def test_forged_signature_on_expired_link_is_bad_signature(self) -> None:
        forged = f"{BASE}?exp={EXPIRY_SECONDS}&sig={'0' * 64}"
        self.assertEqual(
            verify_signed_url(forged, SECRET, EXPIRY + timedelta(days=1)).reason,
            "bad_signature",
        )

    def test_missing_signature(self) -> None:
        url = f"{BASE}?exp={EXPIRY_SECONDS}"
        self.assertEqual(
            verify_signed_url(url, SECRET, BEFORE),
            VerificationResult(False, "missing_signature"),
        )

    def test_duplicate_signature_is_malformed(self) -> None:
        url = self.signed + "&sig=" + "a" * 64
        self.assertEqual(
            verify_signed_url(url, SECRET, BEFORE).reason, "malformed_signature"
        )

    def test_missing_expiry(self) -> None:
        url = f"{BASE}?sig={'a' * 64}"
        self.assertEqual(
            verify_signed_url(url, SECRET, BEFORE),
            VerificationResult(False, "missing_expiry"),
        )

    def test_malformed_expiry(self) -> None:
        for value in ["", "-1", "12.5", "2030-01-01", "abc"]:
            url = f"{BASE}?exp={value}&sig={'a' * 64}"
            self.assertEqual(
                verify_signed_url(url, SECRET, BEFORE).reason,
                "malformed_expiry",
                msg=value,
            )

    def test_duplicate_expiry_is_malformed(self) -> None:
        url = self.signed + f"&exp={EXPIRY_SECONDS}"
        self.assertEqual(
            verify_signed_url(url, SECRET, BEFORE).reason, "malformed_expiry"
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            verify_signed_url(None, SECRET, BEFORE)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_signed_url("", SECRET, BEFORE)
        with self.assertRaises(TypeError):
            verify_signed_url(self.signed, None, BEFORE)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_signed_url(self.signed, "", BEFORE)
        with self.assertRaises(TypeError):
            verify_signed_url(self.signed, SECRET, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_signed_url(self.signed, SECRET, datetime(2030, 1, 1))

    def test_result_to_dict(self) -> None:
        self.assertEqual(
            verify_signed_url(self.signed, SECRET, BEFORE).to_dict(),
            {"valid": True, "reason": "ok"},
        )
        self.assertEqual(
            verify_signed_url(self.signed, SECRET, EXPIRY).to_dict(),
            {"valid": False, "reason": "expired"},
        )


class TestRoundTrip(unittest.TestCase):
    def test_sign_then_verify_with_query_and_bytes_secret(self) -> None:
        url = "http://localhost:8000/api?user=ann&tab=x"
        signed = sign_url(url, b"key", EXPIRY)
        self.assertTrue(verify_signed_url(signed, b"key", BEFORE).valid)
        self.assertFalse(verify_signed_url(signed, b"key", EXPIRY).valid)

    def test_blank_value_parameter_round_trips(self) -> None:
        signed = sign_url(BASE + "?flag=", SECRET, EXPIRY)
        self.assertTrue(verify_signed_url(signed, SECRET, BEFORE).valid)


if __name__ == "__main__":
    unittest.main()
