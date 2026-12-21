import hashlib
import hmac
import unittest

from repo_ready.bot_bridge_webhook_hmac_verifier import (
    DEFAULT_TOLERANCE_S,
    MALFORMED_SIGNATURE,
    MALFORMED_TIMESTAMP,
    MISSING_SIGNATURE,
    MISSING_TIMESTAMP,
    OK,
    REASONS,
    SIGNATURE_MISMATCH,
    TIMESTAMP_IN_FUTURE,
    TIMESTAMP_TOO_OLD,
    VerificationResult,
    compute_signature,
    verify_webhook,
)

SECRET = b"hunter2"
NOW = 1_700_000_000
BODY = b'{"event":"push","repo":"public repo"}'


def _sign(body: bytes = BODY, stamp: int = NOW, secret: bytes = SECRET) -> str:
    return compute_signature(secret, stamp, body)


class TestComputeSignature(unittest.TestCase):
    def test_matches_manual_hmac(self) -> None:
        expected = hmac.new(
            SECRET, f"{NOW}.".encode() + BODY, hashlib.sha256
        ).hexdigest()
        self.assertEqual(_sign(), "sha256=" + expected)

    def test_is_deterministic(self) -> None:
        self.assertEqual(_sign(), _sign())

    def test_timestamp_is_bound_into_signature(self) -> None:
        self.assertNotEqual(_sign(stamp=NOW), _sign(stamp=NOW + 1))

    def test_accepts_bytearray(self) -> None:
        self.assertEqual(
            compute_signature(bytearray(SECRET), NOW, bytearray(BODY)), _sign()
        )

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            compute_signature("hunter2", NOW, BODY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_signature(b"", NOW, BODY)
        with self.assertRaises(TypeError):
            compute_signature(SECRET, NOW, "text")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_signature(SECRET, True, BODY)
        with self.assertRaises(TypeError):
            compute_signature(SECRET, 1.5, BODY)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_signature(SECRET, -1, BODY)


class TestVerifyWebhook(unittest.TestCase):
    def verify(
        self,
        signature: "str | None",
        timestamp: "str | None",
        *,
        body: bytes = BODY,
        now: int = NOW,
        tolerance_s: int = DEFAULT_TOLERANCE_S,
    ) -> VerificationResult:
        return verify_webhook(
            SECRET, body, signature, timestamp, now=now, tolerance_s=tolerance_s
        )

    def test_valid_delivery(self) -> None:
        result = self.verify(_sign(), str(NOW))
        self.assertEqual(result, VerificationResult(True, OK, NOW))
        self.assertTrue(result)

    def test_private_repo_payload(self) -> None:
        body = b'{"event":"push","repo":"private repo"}'
        self.assertTrue(self.verify(_sign(body=body), str(NOW), body=body))

    def test_empty_body_is_signable(self) -> None:
        self.assertTrue(self.verify(_sign(body=b""), str(NOW), body=b""))

    def test_header_whitespace_and_case_are_tolerated(self) -> None:
        signature = "  " + _sign().upper() + " "
        self.assertTrue(self.verify(signature, f" {NOW}\n"))

    def test_tampered_body_is_rejected(self) -> None:
        result = self.verify(_sign(), str(NOW), body=BODY + b" ")
        self.assertEqual(result, VerificationResult(False, SIGNATURE_MISMATCH, NOW))
        self.assertFalse(result)

    def test_wrong_secret_is_rejected(self) -> None:
        result = self.verify(_sign(secret=b"swordfish"), str(NOW))
        self.assertEqual(result.reason, SIGNATURE_MISMATCH)

    def test_swapped_timestamp_is_rejected(self) -> None:
        result = self.verify(_sign(stamp=NOW), str(NOW - 1))
        self.assertEqual(result.reason, SIGNATURE_MISMATCH)

    def test_replay_window_boundaries_are_inclusive(self) -> None:
        for stamp in (NOW - DEFAULT_TOLERANCE_S, NOW + DEFAULT_TOLERANCE_S):
            with self.subTest(stamp=stamp):
                self.assertTrue(self.verify(_sign(stamp=stamp), str(stamp)))

    def test_stale_timestamp_is_rejected(self) -> None:
        stamp = NOW - DEFAULT_TOLERANCE_S - 1
        result = self.verify(_sign(stamp=stamp), str(stamp))
        self.assertEqual(result, VerificationResult(False, TIMESTAMP_TOO_OLD, stamp))

    def test_future_timestamp_is_rejected(self) -> None:
        stamp = NOW + DEFAULT_TOLERANCE_S + 1
        result = self.verify(_sign(stamp=stamp), str(stamp))
        self.assertEqual(
            result, VerificationResult(False, TIMESTAMP_IN_FUTURE, stamp)
        )

    def test_zero_tolerance_requires_exact_time(self) -> None:
        self.assertTrue(self.verify(_sign(), str(NOW), tolerance_s=0))
        stamp = NOW - 1
        result = self.verify(_sign(stamp=stamp), str(stamp), tolerance_s=0)
        self.assertEqual(result.reason, TIMESTAMP_TOO_OLD)

    def test_missing_timestamp(self) -> None:
        for header in (None, "", "   "):
            with self.subTest(header=header):
                result = self.verify(_sign(), header)
                self.assertEqual(
                    result, VerificationResult(False, MISSING_TIMESTAMP)
                )

    def test_malformed_timestamp(self) -> None:
        for header in ("abc", "-5", "1.5", "+170", "1e9", "١٢"):
            with self.subTest(header=header):
                result = self.verify(_sign(), header)
                self.assertEqual(
                    result, VerificationResult(False, MALFORMED_TIMESTAMP)
                )

    def test_missing_signature(self) -> None:
        for header in (None, "", "  "):
            with self.subTest(header=header):
                result = self.verify(header, str(NOW))
                self.assertEqual(
                    result, VerificationResult(False, MISSING_SIGNATURE, NOW)
                )

    def test_malformed_signature(self) -> None:
        digest = _sign()[len("sha256=") :]
        for header in (
            digest,
            "sha1=" + digest,
            "sha256=" + digest[:-1],
            "sha256=" + digest + "0",
            "sha256=" + "g" * 64,
            "sha256=",
            "sha256=" + digest[:32] + " " + digest[33:],
        ):
            with self.subTest(header=header):
                result = self.verify(header, str(NOW))
                self.assertEqual(
                    result, VerificationResult(False, MALFORMED_SIGNATURE, NOW)
                )

    def test_reasons_are_unique_and_complete(self) -> None:
        self.assertEqual(len(REASONS), len(set(REASONS)))
        self.assertEqual(
            set(REASONS),
            {
                OK,
                MISSING_SIGNATURE,
                MALFORMED_SIGNATURE,
                MISSING_TIMESTAMP,
                MALFORMED_TIMESTAMP,
                TIMESTAMP_TOO_OLD,
                TIMESTAMP_IN_FUTURE,
                SIGNATURE_MISMATCH,
            },
        )

    def test_rejects_bad_arguments(self) -> None:
        signature, stamp = _sign(), str(NOW)
        with self.assertRaises(TypeError):
            verify_webhook("hunter2", BODY, signature, stamp, now=NOW)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_webhook(b"", BODY, signature, stamp, now=NOW)
        with self.assertRaises(TypeError):
            verify_webhook(SECRET, "text", signature, stamp, now=NOW)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_webhook(SECRET, BODY, b"sha256=", stamp, now=NOW)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_webhook(SECRET, BODY, signature, NOW, now=NOW)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            verify_webhook(SECRET, BODY, signature, stamp, now=float(NOW))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_webhook(SECRET, BODY, signature, stamp, now=-1)
        with self.assertRaises(ValueError):
            verify_webhook(SECRET, BODY, signature, stamp, now=NOW, tolerance_s=-1)
        with self.assertRaises(TypeError):
            verify_webhook(SECRET, BODY, signature, stamp, now=NOW, tolerance_s=True)


if __name__ == "__main__":
    unittest.main()
