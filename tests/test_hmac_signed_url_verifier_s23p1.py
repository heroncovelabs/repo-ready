import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

from repo_ready import hmac_signed_url_verifier_s23p1 as signer

SECRET = b"test-secret"
EXPIRES = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
NOW = EXPIRES - timedelta(hours=1)
URL = "https://example.com/files/report.pdf?user=42&tag=a&tag=b&empty="


def manual_url(message: str, query: str) -> str:
    """Build a URL signed over a hand-written canonical message."""
    digest = hmac.new(SECRET, message.encode("ascii"), hashlib.sha256).hexdigest()
    return f"https://example.com/p?{query}&signature={digest}"


class TestSignUrl(unittest.TestCase):
    def test_appends_explicit_utc_expiry_and_signature(self) -> None:
        signed = signer.sign_url(URL, SECRET, EXPIRES)
        params = parse_qsl(urlsplit(signed).query, keep_blank_values=True)
        self.assertTrue(signed.startswith("https://example.com/files/report.pdf?"))
        self.assertEqual(
            params[:-1],
            [("user", "42"), ("tag", "a"), ("tag", "b"), ("empty", ""),
             ("expires", "2030-01-02T03:04:05Z")],
        )
        self.assertEqual(params[-1][0], "signature")
        self.assertRegex(params[-1][1], r"\A[0-9a-f]{64}\Z")

    def test_signature_is_hmac_sha256_of_canonical_message(self) -> None:
        message = (
            '["https","example.com","/p",'
            '[["a","1"],["expires","2030-01-02T03:04:05Z"]]]'
        )
        self.assertEqual(
            signer.sign_url("https://example.com/p?a=1", SECRET, EXPIRES),
            manual_url(message, "a=1&expires=2030-01-02T03%3A04%3A05Z"),
        )

    def test_round_trips_various_urls(self) -> None:
        for url in (
            "https://example.com",
            "https://example.com/p?",
            "/download?file=a%2Fb&q=x+y%26z",
            "//cdn.example.com//double",
            "http://[::1]:8080/p?name=%C3%A9",
        ):
            with self.subTest(url=url):
                signed = signer.sign_url(url, SECRET, EXPIRES)
                self.assertTrue(signed.startswith(url.partition("?")[0] + "?"))
                self.assertTrue(signer.verify_url(signed, SECRET, NOW).is_valid)

    def test_rejects_bad_urls(self) -> None:
        for url in (
            "https://example.com/p#top",
            "https://example.com/p#",
            "https://example.com/a b",
            "https://example.com/p\n",
            "https://example.com/p?flag",
            "https://example.com/p?a=1&&b=2",
            "https://example.com/p?a=%FF",
            "https://example.com/\ud800",
            "https://[::1/p",
            "https://example.com/p?expires=1",
            "https://example.com/p?signature=1",
            "https://example.com/p?%73ignature=1",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                signer.sign_url(url, SECRET, EXPIRES)

    def test_rejects_bad_expiry(self) -> None:
        for expires_at in (
            EXPIRES.replace(tzinfo=None),
            EXPIRES.astimezone(timezone(timedelta(hours=2))),
            EXPIRES.replace(microsecond=1),
        ):
            with self.subTest(expires_at=expires_at), self.assertRaises(ValueError):
                signer.sign_url(URL, SECRET, expires_at)
        with self.assertRaises(TypeError):
            signer.sign_url(URL, SECRET, "2030-01-02T03:04:05Z")

    def test_rejects_bad_secret_and_url_types(self) -> None:
        with self.assertRaises(ValueError):
            signer.sign_url(URL, b"", EXPIRES)
        with self.assertRaises(TypeError):
            signer.sign_url(URL, "test-secret", EXPIRES)
        with self.assertRaises(TypeError):
            signer.sign_url(URL.encode(), SECRET, EXPIRES)


class TestVerifyUrl(unittest.TestCase):
    def setUp(self) -> None:
        self.signed = signer.sign_url(URL, SECRET, EXPIRES)

    def assert_reason(self, url: str, reason: str) -> None:
        result = signer.verify_url(url, SECRET, NOW)
        self.assertEqual(result.reason, reason)
        self.assertFalse(result.is_valid)
        self.assertEqual(result.params, ())

    def test_valid_url_returns_application_params(self) -> None:
        result = signer.verify_url(self.signed, SECRET, NOW)
        self.assertTrue(result.is_valid)
        self.assertEqual(result.reason, signer.OK)
        self.assertEqual(result.expires_at, EXPIRES)
        self.assertEqual(
            result.params, (("user", "42"), ("tag", "a"), ("tag", "b"), ("empty", ""))
        )

    def test_expiry_boundary(self) -> None:
        before = signer.verify_url(self.signed, SECRET, EXPIRES - timedelta(microseconds=1))
        self.assertTrue(before.is_valid)
        for now in (EXPIRES, EXPIRES + timedelta(days=1)):
            with self.subTest(now=now):
                result = signer.verify_url(self.signed, SECRET, now)
                self.assertEqual(result.reason, signer.EXPIRED)
                self.assertEqual(result.expires_at, EXPIRES)
                self.assertEqual(result.params, ())

    def test_default_now_uses_current_utc_time(self) -> None:
        requested = []

        class FixedClock(datetime):
            @classmethod
            def now(cls, tz=None):
                requested.append(tz)
                return cls(2030, 1, 2, 3, 4, 5, tzinfo=tz)

        with mock.patch.object(signer, "datetime", FixedClock):
            result = signer.verify_url(self.signed, SECRET)
        self.assertEqual(requested, [timezone.utc])
        self.assertEqual(result.reason, signer.EXPIRED)

    def test_detects_tampering(self) -> None:
        for old, new in (
            ("https:", "http:"),
            ("example.com", "evil.example"),
            ("report.pdf", "secret.pdf"),
            ("report.pdf", "report%2Epdf"),
            ("user=42", "user=43"),
            ("user=42&", ""),
            ("empty=", "empty=&admin=1"),
            ("tag=a&tag=b", "tag=b&tag=a"),
            ("2030", "2031"),
        ):
            with self.subTest(old=old, new=new):
                self.assertIn(old, self.signed)
                self.assert_reason(self.signed.replace(old, new), signer.BAD_SIGNATURE)

    def test_allows_reordering_differently_named_params(self) -> None:
        base, _, query = self.signed.partition("?")
        fields = sorted(query.split("&"), key=lambda field: field.partition("=")[0])
        result = signer.verify_url(f"{base}?{'&'.join(fields)}", SECRET, NOW)
        self.assertTrue(result.is_valid)

    def test_wrong_secret(self) -> None:
        result = signer.verify_url(self.signed, b"other", NOW)
        self.assertEqual(result.reason, signer.BAD_SIGNATURE)
        self.assertIsNone(result.expires_at)

    def test_missing_malformed_and_duplicate_signatures(self) -> None:
        unsigned = self.signed.rpartition("&")[0]
        self.assert_reason(unsigned, signer.MISSING_SIGNATURE)
        self.assert_reason("https://example.com/p", signer.MISSING_SIGNATURE)
        for suffix in ("&signature=", "&signature=abc", "&signature=%C3%A9"):
            with self.subTest(suffix=suffix):
                self.assert_reason(unsigned + suffix, signer.BAD_SIGNATURE)
        duplicate = self.signed + "&" + self.signed.rpartition("&")[2]
        self.assert_reason(duplicate, signer.BAD_SIGNATURE)

    def test_malformed_urls_do_not_raise(self) -> None:
        for url in (
            self.signed + "#x",
            self.signed + " ",
            self.signed + "&",
            self.signed + "&a=%FF",
            self.signed + "\ud800",
            "https://[::1/p",
        ):
            with self.subTest(url=url):
                self.assert_reason(url, signer.MALFORMED_URL)

    def test_authentic_url_with_bad_expires(self) -> None:
        cases = [('[["a","1"]]', "a=1")]
        for value in ("1900000000", "2030-02-30T00:00:00Z", "2030-01-02T03:04:05+00:00"):
            cases.append((f'[["expires","{value}"]]', f"expires={value.replace('+', '%2B')}"))
        twice = "2030-01-02T03:04:05Z"
        cases.append((
            f'[["expires","{twice}"],["expires","{twice}"]]',
            f"expires={twice}&expires={twice}",
        ))
        for pairs, query in cases:
            with self.subTest(query=query):
                url = manual_url(f'["https","example.com","/p",{pairs}]', query)
                self.assert_reason(url, signer.BAD_EXPIRES)

    def test_uses_constant_time_comparison(self) -> None:
        with mock.patch.object(
            signer.hmac, "compare_digest", wraps=hmac.compare_digest
        ) as compare:
            signer.verify_url(self.signed, SECRET, NOW)
        compare.assert_called_once()

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            signer.verify_url(self.signed, b"", NOW)
        with self.assertRaises(TypeError):
            signer.verify_url(self.signed, "test-secret", NOW)
        with self.assertRaises(ValueError):
            signer.verify_url(self.signed, SECRET, NOW.replace(tzinfo=None))
        with self.assertRaises(TypeError):
            signer.verify_url(None, SECRET, NOW)


if __name__ == "__main__":
    unittest.main()
