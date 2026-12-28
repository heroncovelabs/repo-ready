import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_162 import (
    SanitizedUrl,
    UrlSanitizeError,
    is_private_host,
    normalize_allowlist,
    sanitize_url,
    sanitize_urls,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_normalizes_scheme_host_default_port_and_fragment(self) -> None:
        result = sanitize_url("HTTPS://Example.com:443/a/../b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(
                scheme="https",
                host="example.com",
                port=None,
                path="/b",
                query="a=2&z=1",
                url="https://example.com/b?a=2&z=1",
            ),
        )

    def test_http_default_port_dropped_and_custom_port_kept(self) -> None:
        self.assertIsNone(sanitize_url("http://example.com:80/").port)
        result = sanitize_url("http://example.com:8080/x")
        self.assertEqual(result.port, 8080)
        self.assertEqual(result.url, "http://example.com:8080/x")

    def test_empty_path_becomes_slash(self) -> None:
        result = sanitize_url("https://example.com")
        self.assertEqual(result.path, "/")
        self.assertEqual(result.url, "https://example.com/")

    def test_query_sorted_and_deterministic(self) -> None:
        a = sanitize_url("https://example.com/p?b=2&a=1&a=0")
        b = sanitize_url("https://example.com/p?a=0&a=1&b=2")
        self.assertEqual(a.query, "a=0&a=1&b=2")
        self.assertEqual(a, b)

    def test_flag_query_parameter_without_value(self) -> None:
        result = sanitize_url("https://example.com/?flag&a=1")
        self.assertEqual(result.query, "a=1&flag")

    def test_value_containing_equals_is_encoded(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/?a=b=c").query, "a=b%3Dc")

    def test_encoded_slash_in_path_preserved(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a%2Fb").path, "/a%2Fb")

    def test_trailing_dot_host_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com./")

    def test_empty_entry_among_valid_allowlist_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            normalize_allowlist(["example.com", ""])

    def test_empty_query_pieces_ignored(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/?&&a=1&").query, "a=1")

    def test_dot_segments_resolved(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a/./b/../c").path, "/a/c")
        self.assertEqual(sanitize_url("https://example.com/../../x").path, "/x")

    def test_trailing_dot_segment_keeps_directory(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a/b/..").path, "/a/")

    def test_surrounding_whitespace_stripped(self) -> None:
        self.assertEqual(sanitize_url("  https://example.com/  ").host, "example.com")

    def test_public_ip_literal_allowed(self) -> None:
        result = sanitize_url("https://8.8.8.8/dns")
        self.assertEqual(result.host, "8.8.8.8")

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("https://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.host = "other.com"  # type: ignore[misc]


class TestAllowlist(unittest.TestCase):
    def test_exact_host_match(self) -> None:
        result = sanitize_url("https://api.example.com/", allowlist=["API.example.com"])
        self.assertEqual(result.host, "api.example.com")

    def test_host_outside_allowlist_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://evil.com/", allowlist=["example.com"])

    def test_wildcard_matches_subdomain_only(self) -> None:
        self.assertEqual(
            sanitize_url("https://a.b.example.com/", allowlist=["*.example.com"]).host,
            "a.b.example.com",
        )
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com/", allowlist=["*.example.com"])
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://badexample.com/", allowlist=["*.example.com"])

    def test_empty_allowlist_means_no_restriction(self) -> None:
        self.assertEqual(sanitize_url("https://any.org/", allowlist=[]).host, "any.org")

    def test_normalize_allowlist_sorts_and_dedupes(self) -> None:
        self.assertEqual(
            normalize_allowlist(["B.com", "a.com", " a.com ", "*.c.com"]),
            ("*.c.com", "a.com", "b.com"),
        )

    def test_normalize_allowlist_none(self) -> None:
        self.assertEqual(normalize_allowlist(None), ())

    def test_normalize_allowlist_errors(self) -> None:
        for bad in ([""], ["   "], ["bad host"], ["*."], ["a..com"], [3], "example.com"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                normalize_allowlist(bad)  # type: ignore[arg-type]


class TestSsrfRejection(unittest.TestCase):
    def test_loopback_rejected(self) -> None:
        for url in ("http://127.0.0.1/", "http://localhost/", "http://[::1]/"):
            with self.subTest(url=url):
                with self.assertRaises(UrlSanitizeError):
                    sanitize_url(url)

    def test_private_ranges_rejected(self) -> None:
        for url in (
            "http://10.0.0.1/",
            "http://192.168.1.1/",
            "http://172.16.0.5/",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
        ):
            with self.subTest(url=url):
                with self.assertRaises(UrlSanitizeError):
                    sanitize_url(url)

    def test_private_allowed_with_flag(self) -> None:
        result = sanitize_url("http://10.0.0.1:8000/x", allow_private=True)
        self.assertEqual(result.host, "10.0.0.1")
        self.assertEqual(result.port, 8000)

    def test_is_private_host(self) -> None:
        self.assertTrue(is_private_host("10.1.2.3"))
        self.assertTrue(is_private_host("[fe80::1]"))
        self.assertFalse(is_private_host("93.184.216.34"))
        self.assertFalse(is_private_host("example.com"))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_url(self) -> None:
        for bad in (None, 42, b"https://example.com/"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_empty_and_blank_url(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_too_long_url(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com/" + "a" * 2048)

    def test_max_length_boundary_accepted(self) -> None:
        prefix = "https://example.com/"
        url = prefix + "a" * (2048 - len(prefix))
        self.assertEqual(len(sanitize_url(url).url), 2048)

    def test_whitespace_or_control_chars_rejected(self) -> None:
        for bad in ("https://exa mple.com/", "https://example.com/\x01", "https://example.com/\n"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_unsupported_scheme(self) -> None:
        for bad in ("ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)", "example.com"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_credentials_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://user:pass@example.com/")

    def test_missing_host(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https:///path")

    def test_invalid_host(self) -> None:
        for bad in ("https://-bad.com/", "https://exa_mple.com/", "https://a..b.com/"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_port_out_of_range(self) -> None:
        for bad in ("https://example.com:0/", "https://example.com:70000/"):
            with self.subTest(bad=bad), self.assertRaises(UrlSanitizeError):
                sanitize_url(bad)

    def test_malformed_port(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com:abc/")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlSanitizeError, ValueError))


class TestSanitizeUrls(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        results = sanitize_urls(
            [
                "https://b.example.com/",
                "https://A.example.com:443/",
                "https://a.example.com/",
                "https://a.example.com/?x=1",
            ]
        )
        self.assertEqual(
            [r.url for r in results],
            [
                "https://a.example.com/",
                "https://a.example.com/?x=1",
                "https://b.example.com/",
            ],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(sanitize_urls([]), [])

    def test_generator_input(self) -> None:
        results = sanitize_urls(u for u in ("https://z.com/", "https://y.com/"))
        self.assertEqual([r.host for r in results], ["y.com", "z.com"])

    def test_one_invalid_entry_raises(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["https://ok.com/", "ftp://bad.com/"])

    def test_allowlist_and_private_propagate(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["https://other.com/"], allowlist=["example.com"])
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["http://10.0.0.1/"])
        results = sanitize_urls(["http://10.0.0.1/"], allow_private=True)
        self.assertEqual(results[0].host, "10.0.0.1")

    def test_string_input_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls("https://example.com/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
