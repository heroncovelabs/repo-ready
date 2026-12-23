import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.hmac_signed_url_verifier_a23p2_d23m2_103 import (
    REASON_BAD_SIGNATURE,
    REASON_EXPIRED,
    REASON_MALFORMED_EXPIRATION,
    REASON_MISSING_EXPIRATION,
    REASON_MISSING_SIGNATURE,
    REASON_OK,
    VerificationResult,
    sign_params,
    verify_params,
)

SECRET = b"test-secret"
UTC = timezone.utc
# 2024-01-01T00:00:00Z
EXP = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
EXP_SECONDS = "1704067200"


def expected_sig(secret: bytes, canonical: str) -> str:
    return hmac.new(secret, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


class TestSign(unittest.TestCase):
    def test_adds_exp_and_sig(self) -> None:
        signed = sign_params({"user": "ann"}, SECRET, EXP)
        self.assertEqual(signed["exp"], EXP_SECONDS)
        self.assertEqual(
            signed["sig"],
            expected_sig(SECRET, "exp=1704067200&user=ann"),
        )
        self.assertEqual(set(signed), {"user", "exp", "sig"})

    def test_canonical_order_is_sorted_regardless_of_input_order(self) -> None:
        signed = sign_params({"b": "2", "a": "1"}, SECRET, EXP)
        self.assertEqual(
            signed["sig"], expected_sig(SECRET, "a=1&b=2&exp=1704067200")
        )

    def test_values_are_percent_encoded_in_canonical_form(self) -> None:
        signed = sign_params({"q": "a b&c"}, SECRET, EXP)
        self.assertEqual(
            signed["sig"], expected_sig(SECRET, "exp=1704067200&q=a%20b%26c")
        )

    def test_non_utc_aware_datetime_is_converted(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        local = datetime(2024, 1, 1, 2, 0, 0, tzinfo=plus_two)
        self.assertEqual(sign_params({}, SECRET, local)["exp"], EXP_SECONDS)

    def test_fractional_seconds_truncate_toward_past(self) -> None:
        instant = EXP + timedelta(microseconds=999999)
        self.assertEqual(sign_params({}, SECRET, instant)["exp"], EXP_SECONDS)

    def test_empty_params_still_signed(self) -> None:
        signed = sign_params({}, SECRET, EXP)
        self.assertEqual(set(signed), {"exp", "sig"})
        self.assertEqual(signed["sig"], expected_sig(SECRET, "exp=1704067200"))

    def test_input_mapping_not_modified(self) -> None:
        original = {"a": "1"}
        sign_params(original, SECRET, EXP)
        self.assertEqual(original, {"a": "1"})

    def test_reserved_exp_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_params({"exp": "1"}, SECRET, EXP)

    def test_reserved_sig_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_params({"sig": "x"}, SECRET, EXP)

    def test_empty_secret_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_params({}, b"", EXP)

    def test_str_secret_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sign_params({}, "secret", EXP)  # type: ignore[arg-type]

    def test_naive_expiry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_params({}, SECRET, datetime(2024, 1, 1))

    def test_non_datetime_expiry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sign_params({}, SECRET, 1704067200)  # type: ignore[arg-type]

    def test_empty_parameter_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sign_params({"": "x"}, SECRET, EXP)

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sign_params({"n": 1}, SECRET, EXP)  # type: ignore[dict-item]

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sign_params({1: "x"}, SECRET, EXP)  # type: ignore[dict-item]


class TestVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.signed = sign_params({"user": "ann", "file": "a.txt"}, SECRET, EXP)

    def test_valid_before_expiry(self) -> None:
        now = EXP - timedelta(seconds=1)
        result = verify_params(self.signed, SECRET, now)
        self.assertEqual(result, VerificationResult(True, REASON_OK, 1704067200))

    def test_valid_one_microsecond_before_expiry(self) -> None:
        now = EXP - timedelta(microseconds=1)
        self.assertTrue(verify_params(self.signed, SECRET, now).valid)

    def test_expired_exactly_at_expiry_instant(self) -> None:
        result = verify_params(self.signed, SECRET, EXP)
        self.assertFalse(result.valid)
        self.assertEqual(result.reason, REASON_EXPIRED)
        self.assertEqual(result.expires_at, 1704067200)

    def test_expired_well_after_expiry(self) -> None:
        now = EXP + timedelta(days=1)
        self.assertEqual(verify_params(self.signed, SECRET, now).reason, REASON_EXPIRED)

    def test_now_in_non_utc_zone_is_compared_as_instant(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        # 2023-12-31T19:00:00-05:00 is 2024-01-01T00:00:00Z: expired.
        now = datetime(2023, 12, 31, 19, 0, 0, tzinfo=minus_five)
        self.assertEqual(verify_params(self.signed, SECRET, now).reason, REASON_EXPIRED)

    def test_tampered_value_rejected(self) -> None:
        tampered = dict(self.signed, user="bob")
        result = verify_params(tampered, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)
        self.assertFalse(result.valid)

    def test_extended_expiry_rejected(self) -> None:
        forged = dict(self.signed, exp="1704153600")
        result = verify_params(forged, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)
        self.assertEqual(result.expires_at, 1704153600)

    def test_added_parameter_rejected(self) -> None:
        forged = dict(self.signed, admin="1")
        result = verify_params(forged, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)

    def test_wrong_secret_rejected(self) -> None:
        result = verify_params(self.signed, b"other", EXP - timedelta(seconds=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)

    def test_bad_signature_takes_precedence_over_expiry(self) -> None:
        forged = dict(self.signed, sig="0" * 64)
        result = verify_params(forged, SECRET, EXP + timedelta(days=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)

    def test_missing_signature(self) -> None:
        params = {k: v for k, v in self.signed.items() if k != "sig"}
        result = verify_params(params, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result, VerificationResult(False, REASON_MISSING_SIGNATURE, None))

    def test_missing_expiration(self) -> None:
        params = {k: v for k, v in self.signed.items() if k != "exp"}
        result = verify_params(params, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result, VerificationResult(False, REASON_MISSING_EXPIRATION, None))

    def test_malformed_expiration_values(self) -> None:
        for raw in ["", "+5", "-1", "1.5", "abc", " 1704067200", "1e9"]:
            with self.subTest(raw=raw):
                params = dict(self.signed, exp=raw)
                result = verify_params(params, SECRET, EXP - timedelta(seconds=1))
                self.assertEqual(result.reason, REASON_MALFORMED_EXPIRATION)
                self.assertIsNone(result.expires_at)

    def test_signature_check_is_case_sensitive(self) -> None:
        upper = dict(self.signed, sig=self.signed["sig"].upper())
        result = verify_params(upper, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(result.reason, REASON_BAD_SIGNATURE)

    def test_round_trip_with_special_characters(self) -> None:
        signed = sign_params({"next": "/a?b=c&d=e f"}, SECRET, EXP)
        result = verify_params(signed, SECRET, EXP - timedelta(seconds=1))
        self.assertTrue(result.valid)

    def test_verify_does_not_modify_input(self) -> None:
        params = dict(self.signed)
        verify_params(params, SECRET, EXP - timedelta(seconds=1))
        self.assertEqual(params, self.signed)

    def test_naive_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            verify_params(self.signed, SECRET, datetime(2023, 1, 1))

    def test_empty_secret_rejected(self) -> None:
        with self.assertRaises(ValueError):
            verify_params(self.signed, b"", EXP)

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            verify_params({"sig": 1}, SECRET, EXP)  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
