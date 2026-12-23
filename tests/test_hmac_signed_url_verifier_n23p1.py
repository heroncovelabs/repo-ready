import hashlib
import hmac
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock
from urllib.parse import parse_qsl, urlsplit

from repo_ready import hmac_signed_url_verifier_n23p1 as signer
from repo_ready.hmac_signed_url_verifier_n23p1 import (
    ExpiredUrlError,
    InvalidSignatureError,
    SignedUrlError,
    format_utc_timestamp,
    parse_utc_timestamp,
    sign_url,
    verify_url,
)

KEY = b"hunter2"
OTHER_KEY = b"hunter3"
EXPIRES = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
BEFORE = EXPIRES - timedelta(seconds=1)
BASE_URL = "https://example.com/files/report.pdf?user=alice&mode=view"


def query_of(url: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(url).query, keep_blank_values=True)


def replace_param(url: str, name: str, value: str) -> str:
    parts = urlsplit(url)
    pairs = [(k, value if k == name else v) for k, v in query_of(url)]
    query = "&".join(f"{k}={v}" for k, v in pairs)
    return parts._replace(query=query).geturl()


class TimestampTests(unittest.TestCase):
    def test_format_utc(self) -> None:
        self.assertEqual(format_utc_timestamp(EXPIRES), "2026-12-23T12:00:00Z")

    def test_format_converts_offset_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        moment = datetime(2026, 12, 23, 14, 0, 0, tzinfo=plus_two)
        self.assertEqual(format_utc_timestamp(moment), "2026-12-23T12:00:00Z")

    def test_format_truncates_microseconds(self) -> None:
        moment = EXPIRES.replace(microsecond=999_999)
        self.assertEqual(format_utc_timestamp(moment), "2026-12-23T12:00:00Z")

    def test_format_rejects_naive(self) -> None:
        with self.assertRaises(SignedUrlError):
            format_utc_timestamp(datetime(2026, 12, 23, 12, 0, 0))

    def test_format_rejects_non_datetime(self) -> None:
        with self.assertRaises(TypeError):
            format_utc_timestamp("2026-12-23T12:00:00Z")  # type: ignore[arg-type]

    def test_parse_round_trip(self) -> None:
        parsed = parse_utc_timestamp("2026-12-23T12:00:00Z")
        self.assertEqual(parsed, EXPIRES)
        self.assertEqual(parsed.tzinfo, timezone.utc)

    def test_parse_rejects_malformed(self) -> None:
        for value in (
            "",
            "2026-12-23",
            "2026-12-23T12:00:00",
            "2026-12-23T12:00:00+00:00",
            "2026-12-23 12:00:00Z",
            "2026-1-23T12:00:00Z",
            "2026-02-30T12:00:00Z",
            "1766491200",
        ):
            with self.subTest(value=value), self.assertRaises(SignedUrlError):
                parse_utc_timestamp(value)

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_utc_timestamp(1766491200)  # type: ignore[arg-type]


class SignUrlTests(unittest.TestCase):
    def test_appends_expires_and_signature(self) -> None:
        signed = sign_url(BASE_URL, KEY, EXPIRES)
        pairs = query_of(signed)
        self.assertEqual(
            [name for name, _ in pairs], ["user", "mode", "expires", "signature"]
        )
        self.assertEqual(dict(pairs)["expires"], "2026-12-23T12:00:00Z")
        self.assertRegex(dict(pairs)["signature"], r"^[0-9a-f]{64}$")
        self.assertTrue(signed.startswith("https://example.com/files/report.pdf?"))

    def test_signature_matches_independent_hmac(self) -> None:
        signed = sign_url("https://example.com/a?b=2&a=1", KEY, EXPIRES)
        message = "\n".join(
            ["https", "example.com", "/a", "a=1&b=2&expires=2026-12-23T12%3A00%3A00Z"]
        )
        expected = hmac.new(KEY, message.encode(), hashlib.sha256).hexdigest()
        self.assertEqual(dict(query_of(signed))["signature"], expected)

    def test_deterministic(self) -> None:
        self.assertEqual(
            sign_url(BASE_URL, KEY, EXPIRES), sign_url(BASE_URL, KEY, EXPIRES)
        )

    def test_signature_independent_of_param_order(self) -> None:
        a = sign_url("https://example.com/p?x=1&y=2", KEY, EXPIRES)
        b = sign_url("https://example.com/p?y=2&x=1", KEY, EXPIRES)
        self.assertEqual(dict(query_of(a))["signature"], dict(query_of(b))["signature"])

    def test_signature_independent_of_percent_encoding(self) -> None:
        a = sign_url("https://example.com/p?q=a%20b", KEY, EXPIRES)
        b = sign_url("https://example.com/p?q=a+b", KEY, EXPIRES)
        self.assertEqual(a, b)

    def test_different_keys_give_different_signatures(self) -> None:
        self.assertNotEqual(
            sign_url(BASE_URL, KEY, EXPIRES), sign_url(BASE_URL, OTHER_KEY, EXPIRES)
        )

    def test_url_without_query_or_path(self) -> None:
        signed = sign_url("https://example.com", KEY, EXPIRES)
        self.assertEqual(verify_url(signed, KEY, BEFORE), ())

    def test_special_characters_are_encoded(self) -> None:
        url = "https://example.com/p?name=J%C3%B6rg%20%26%20co&eq=%3D"
        signed = sign_url(url, KEY, EXPIRES)
        self.assertIn("name=J%C3%B6rg%20%26%20co", signed)
        self.assertEqual(
            verify_url(signed, KEY, BEFORE), (("name", "Jörg & co"), ("eq", "="))
        )

    def test_rejects_reserved_params(self) -> None:
        for url in (
            "https://example.com/p?expires=2030-01-01T00:00:00Z",
            "https://example.com/p?a=1&signature=abc",
        ):
            with self.subTest(url=url), self.assertRaises(SignedUrlError):
                sign_url(url, KEY, EXPIRES)

    def test_rejects_invalid_urls(self) -> None:
        for url in (
            "",
            "example.com/p",
            "/relative/path?a=1",
            "ftp://example.com/file",
            "https:///no-host",
            "https://example.com/p#frag",
            "https://example.com/p#",
            "https://example.com/p?a=1&&b=2",
            "https://example.com/p?novalue",
            "https://example.com/p?a=%ff",
            "https://[::1/p",
        ):
            with self.subTest(url=url), self.assertRaises(SignedUrlError):
                sign_url(url, KEY, EXPIRES)

    def test_rejects_non_string_url(self) -> None:
        with self.assertRaises(TypeError):
            sign_url(b"https://example.com", KEY, EXPIRES)  # type: ignore[arg-type]

    def test_rejects_bad_keys(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url(BASE_URL, b"", EXPIRES)
        with self.assertRaises(TypeError):
            sign_url(BASE_URL, "hunter2", EXPIRES)  # type: ignore[arg-type]

    def test_rejects_naive_expiration(self) -> None:
        with self.assertRaises(SignedUrlError):
            sign_url(BASE_URL, KEY, datetime(2026, 12, 23, 12, 0, 0))

    def test_blank_values_and_duplicates_preserved(self) -> None:
        signed = sign_url("https://example.com/p?tag=b&tag=a&empty=", KEY, EXPIRES)
        self.assertEqual(
            verify_url(signed, KEY, BEFORE),
            (("tag", "b"), ("tag", "a"), ("empty", "")),
        )


class VerifyUrlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.signed = sign_url(BASE_URL, KEY, EXPIRES)

    def test_returns_params_in_original_order(self) -> None:
        self.assertEqual(
            verify_url(self.signed, KEY, BEFORE), (("user", "alice"), ("mode", "view"))
        )

    def test_accepts_now_in_other_timezone(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        now = datetime(2026, 12, 23, 6, 59, 59, tzinfo=minus_five)
        self.assertEqual(len(verify_url(self.signed, KEY, now)), 2)

    def test_accepts_reordered_params(self) -> None:
        parts = urlsplit(self.signed)
        reordered = "&".join(reversed(parts.query.split("&")))
        url = parts._replace(query=reordered).geturl()
        self.assertEqual(
            verify_url(url, KEY, BEFORE), (("mode", "view"), ("user", "alice"))
        )

    def test_accepts_uppercase_scheme(self) -> None:
        self.assertEqual(
            len(verify_url(self.signed.replace("https", "HTTPS", 1), KEY, BEFORE)), 2
        )

    def test_expired_exactly_at_expiration(self) -> None:
        with self.assertRaises(ExpiredUrlError):
            verify_url(self.signed, KEY, EXPIRES)

    def test_expired_after_expiration(self) -> None:
        with self.assertRaises(ExpiredUrlError) as ctx:
            verify_url(self.signed, KEY, EXPIRES + timedelta(days=1))
        self.assertIn("2026-12-23T12:00:00Z", str(ctx.exception))

    def test_microsecond_before_expiration_is_valid(self) -> None:
        now = EXPIRES - timedelta(microseconds=1)
        self.assertEqual(len(verify_url(self.signed, KEY, now)), 2)

    def test_wrong_key(self) -> None:
        with self.assertRaises(InvalidSignatureError):
            verify_url(self.signed, OTHER_KEY, BEFORE)

    def test_tampered_param_value(self) -> None:
        with self.assertRaises(InvalidSignatureError):
            verify_url(replace_param(self.signed, "user", "mallory"), KEY, BEFORE)

    def test_tampered_expiration(self) -> None:
        url = replace_param(self.signed, "expires", "2099-01-01T00:00:00Z")
        with self.assertRaises(InvalidSignatureError):
            verify_url(url, KEY, EXPIRES + timedelta(days=1))

    def test_signature_checked_before_expiration(self) -> None:
        with self.assertRaises(InvalidSignatureError):
            verify_url(self.signed, OTHER_KEY, EXPIRES + timedelta(days=1))

    def test_added_param(self) -> None:
        with self.assertRaises(InvalidSignatureError):
            verify_url(self.signed + "&admin=1", KEY, BEFORE)

    def test_removed_param(self) -> None:
        url = self.signed.replace("user=alice&", "")
        with self.assertRaises(InvalidSignatureError):
            verify_url(url, KEY, BEFORE)

    def test_changed_path_or_host(self) -> None:
        for url in (
            self.signed.replace("/files/report.pdf", "/files/secret.pdf"),
            self.signed.replace("example.com", "evil.example"),
            self.signed.replace("https://", "http://", 1),
        ):
            with self.subTest(url=url), self.assertRaises(InvalidSignatureError):
                verify_url(url, KEY, BEFORE)

    def test_tampered_signature(self) -> None:
        signature = dict(query_of(self.signed))["signature"]
        flipped = ("0" if signature[0] != "0" else "1") + signature[1:]
        with self.assertRaises(InvalidSignatureError):
            verify_url(replace_param(self.signed, "signature", flipped), KEY, BEFORE)

    def test_malformed_signature(self) -> None:
        signature = dict(query_of(self.signed))["signature"]
        for bad in ("", "abc", signature.upper(), signature + "0", "g" * 64):
            url = replace_param(self.signed, "signature", bad)
            with self.subTest(bad=bad), self.assertRaises(InvalidSignatureError):
                verify_url(url, KEY, BEFORE)

    def test_missing_signature(self) -> None:
        url = self.signed.split("&signature=")[0]
        with self.assertRaises(InvalidSignatureError):
            verify_url(url, KEY, BEFORE)

    def test_missing_expires(self) -> None:
        url = self.signed.replace("&expires=2026-12-23T12%3A00%3A00Z", "")
        with self.assertRaises(InvalidSignatureError):
            verify_url(url, KEY, BEFORE)

    def test_duplicate_reserved_params(self) -> None:
        signature = dict(query_of(self.signed))["signature"]
        for extra in (f"&signature={signature}", "&expires=2026-12-23T12%3A00%3A00Z"):
            with self.subTest(extra=extra), self.assertRaises(InvalidSignatureError):
                verify_url(self.signed + extra, KEY, BEFORE)

    def test_signed_but_malformed_expires_is_rejected(self) -> None:
        with mock.patch.object(
            signer, "format_utc_timestamp", return_value="not-a-time"
        ):
            signed = sign_url(BASE_URL, KEY, EXPIRES)
        with self.assertRaises(SignedUrlError) as ctx:
            verify_url(signed, KEY, BEFORE)
        self.assertNotIsInstance(ctx.exception, (InvalidSignatureError, ExpiredUrlError))

    def test_uses_constant_time_comparison(self) -> None:
        with mock.patch.object(
            signer.hmac, "compare_digest", wraps=hmac.compare_digest
        ) as spy:
            verify_url(self.signed, KEY, BEFORE)
        spy.assert_called_once()

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(SignedUrlError):
            verify_url(self.signed, KEY, datetime(2026, 12, 23, 11, 0, 0))
        with self.assertRaises(TypeError):
            verify_url(self.signed, KEY, "2026-12-23")  # type: ignore[arg-type]
        with self.assertRaises(SignedUrlError):
            verify_url(self.signed, b"", BEFORE)
        with self.assertRaises(TypeError):
            verify_url(self.signed, "hunter2", BEFORE)  # type: ignore[arg-type]
        with self.assertRaises(SignedUrlError):
            verify_url(self.signed + "#frag", KEY, BEFORE)
        with self.assertRaises(SignedUrlError):
            verify_url("not a url", KEY, BEFORE)

    def test_error_messages_do_not_leak_key(self) -> None:
        for key in (OTHER_KEY, KEY):
            try:
                verify_url(self.signed, key, EXPIRES + timedelta(days=1))
            except SignedUrlError as exc:
                self.assertNotIn("hunter", str(exc))

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(SignedUrlError, ValueError))
        self.assertTrue(issubclass(InvalidSignatureError, SignedUrlError))
        self.assertTrue(issubclass(ExpiredUrlError, SignedUrlError))


if __name__ == "__main__":
    unittest.main()
