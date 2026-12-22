import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

from repo_ready.hmac_signed_url_verifier import (
    ExpiredURLError,
    InvalidSignatureError,
    SignedURLError,
    sign_url,
    verify_url,
)

SECRET = b"test-secret"
NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=1)
URL = "https://example.com/files/report?user=42&tag=b&tag=a"


def _sign(url: str = URL) -> str:
    return sign_url(url, SECRET, LATER)


def _signed_raw(expires_pairs: str, message_pairs: str) -> str:
    """Build a correctly signed URL that sign_url itself would never emit."""
    message = f'["","","/f",[{message_pairs}]]'.encode("ascii")
    digest = hmac.new(SECRET, message, hashlib.sha256).hexdigest()
    return f"/f?{expires_pairs}&signature={digest}"


class TestSignUrl(unittest.TestCase):
    def test_exact_output(self) -> None:
        message = b'["","","/f",[["a","1"],["expires","2030-01-01T13:00:00Z"]]]'
        digest = hmac.new(SECRET, message, hashlib.sha256).hexdigest()
        self.assertEqual(
            sign_url("/f?a=1", SECRET, LATER),
            f"/f?a=1&expires=2030-01-01T13%3A00%3A00Z&signature={digest}",
        )

    def test_truncates_fraction_of_a_second(self) -> None:
        signed = sign_url("/f", SECRET, LATER.replace(microsecond=999_999))
        self.assertEqual(verify_url(signed, SECRET, NOW).expires_at, LATER)

    def test_rejects_non_utc_expiry(self) -> None:
        for value in (
            LATER.replace(tzinfo=None),
            LATER.astimezone(timezone(timedelta(hours=2))),
            "2030-01-01T13:00:00Z",
        ):
            with self.subTest(value=value), self.assertRaises(SignedURLError):
                sign_url(URL, SECRET, value)

    def test_rejects_bad_secret(self) -> None:
        for secret in (b"", "text", None):
            with self.subTest(secret=secret):
                with self.assertRaises(SignedURLError):
                    sign_url(URL, secret, LATER)
                with self.assertRaises(SignedURLError):
                    verify_url(_sign(), secret, NOW)

    def test_rejects_bad_url(self) -> None:
        for url in (
            "",
            None,
            "/f#part",
            "/f#",
            "/f?a=1 2",
            " /f",
            "/f\n",
            "http://[bad/f",
            "////host/f",
            "/f?a=%ff",
            "/f?a=\ud800",
            "/f?expires=1",
            "/f?signature=1",
            "/f?%73ignature=1",
        ):
            with self.subTest(url=url), self.assertRaises(SignedURLError):
                sign_url(url, SECRET, LATER)


class TestVerifyUrl(unittest.TestCase):
    def test_round_trip(self) -> None:
        result = verify_url(_sign(), SECRET, NOW)
        self.assertEqual(result.params, (("user", "42"), ("tag", "b"), ("tag", "a")))
        self.assertEqual(result.expires_at, LATER)

    def test_round_trip_special_values(self) -> None:
        signed = _sign("/f?q=a%26b%3Dc&empty=&u=%C3%A9&plus=1%2B1&s=x+y")
        self.assertEqual(
            verify_url(signed, SECRET, NOW).params,
            (("q", "a&b=c"), ("empty", ""), ("u", "é"), ("plus", "1+1"), ("s", "x y")),
        )

    def test_allows_reordering_distinct_names(self) -> None:
        parts = urlsplit(_sign("/f?a=1&b=2"))
        query = "&".join(reversed(parts.query.split("&")))
        result = verify_url(f"/f?{query}", SECRET, NOW)
        self.assertEqual(result.params, (("b", "2"), ("a", "1")))

    def test_rejects_tampering(self) -> None:
        signed = _sign()
        for old, new in (
            ("https:", "http:"),
            ("example.com", "evil.example"),
            ("/files/report", "/files/secret"),
            ("user=42", "user=43"),
            ("user=42", "usex=42"),
            ("user=42&", ""),
            ("user=42", "user=42&admin=1"),
            ("tag=b&tag=a", "tag=a&tag=b"),
            ("13%3A00", "14%3A00"),
        ):
            with self.subTest(old=old, new=new):
                self.assertIn(old, signed)
                with self.assertRaises(InvalidSignatureError):
                    verify_url(signed.replace(old, new), SECRET, NOW)

    def test_rejects_wrong_secret(self) -> None:
        with self.assertRaises(InvalidSignatureError):
            verify_url(_sign(), b"other", NOW)

    def test_rejects_missing_malformed_or_repeated_signature(self) -> None:
        signed = _sign()
        base, digest = signed.split("&signature=")
        for url in (
            base,
            f"{base}&signature=",
            f"{base}&signature={digest[:-1]}",
            f"{base}&signature={digest.upper()}",
            f"{base}&signature=%C3%A9",
            f"{signed}&signature={digest}",
        ):
            with self.subTest(url=url), self.assertRaises(InvalidSignatureError):
                verify_url(url, SECRET, NOW)

    def test_expiry_boundary(self) -> None:
        signed = _sign()
        verify_url(signed, SECRET, LATER - timedelta(microseconds=1))
        for now in (LATER, LATER + timedelta(days=1)):
            with self.subTest(now=now), self.assertRaises(ExpiredURLError):
                verify_url(signed, SECRET, now)

    def test_tampered_expired_url_reports_bad_signature(self) -> None:
        url = _sign().replace("user=42", "user=43")
        with self.assertRaises(InvalidSignatureError):
            verify_url(url, SECRET, LATER)

    def test_default_clock(self) -> None:
        past = sign_url("/f", SECRET, datetime(2000, 1, 1, tzinfo=timezone.utc))
        with self.assertRaises(ExpiredURLError):
            verify_url(past, SECRET)
        future = sign_url("/f", SECRET, datetime.max.replace(tzinfo=timezone.utc))
        verify_url(future, SECRET)

    def test_rejects_non_utc_now(self) -> None:
        with self.assertRaises(SignedURLError):
            verify_url(_sign(), SECRET, NOW.replace(tzinfo=None))

    def test_rejects_signed_but_invalid_expiry(self) -> None:
        cases = [_signed_raw("a=1", '["a","1"]')]
        for value in ("1893502800", "2030-13-01T00:00:00Z", "2030-01-01T00:00:00"):
            cases.append(_signed_raw(f"expires={value}", f'["expires","{value}"]'))
        value = "2030-01-01T13:00:00Z"
        pair = f'["expires","{value}"]'
        cases.append(_signed_raw(f"expires={value}&expires={value}", f"{pair},{pair}"))
        for url in cases:
            with self.subTest(url=url), self.assertRaises(SignedURLError) as caught:
                verify_url(url, SECRET, NOW)
            self.assertNotIsInstance(caught.exception, InvalidSignatureError)

    def test_uses_constant_time_comparison(self) -> None:
        signed = _sign()
        with mock.patch("hmac.compare_digest", return_value=False) as compare:
            with self.assertRaises(InvalidSignatureError):
                verify_url(signed, SECRET, NOW)
        digest = dict(parse_qsl(urlsplit(signed).query))["signature"].encode()
        compare.assert_called_once_with(digest, digest)


if __name__ == "__main__":
    unittest.main()
