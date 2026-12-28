import unittest

from repo_ready.d28d_url_sanitize_032 import (
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_normalizes_scheme_host_port_and_fragment(self) -> None:
        result = sanitize_url("  HTTPS://Example.COM.:443/a/./b/../c?b=2&a=1#frag  ")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com/a/c?a=1&b=2",
                scheme="https",
                host="example.com",
                port=None,
                path="/a/c",
                query=(("a", "1"), ("b", "2")),
            ),
        )

    def test_keeps_non_default_port(self) -> None:
        result = sanitize_url("http://example.com:8080")
        self.assertEqual((result.url, result.port, result.path), ("http://example.com:8080/", 8080, "/"))
        self.assertEqual(sanitize_url("http://example.com:80/").url, "http://example.com/")
        self.assertEqual(sanitize_url("http://example.com:443/").url, "http://example.com:443/")

    def test_query_sorting_is_deterministic(self) -> None:
        first = sanitize_url("https://example.com/?z=1&a=2&a=1&empty=")
        second = sanitize_url("https://example.com/?a=1&empty=&z=1&a=2")
        self.assertEqual(first, second)
        self.assertEqual(first.url, "https://example.com/?a=1&a=2&empty=&z=1")

    def test_query_values_are_reencoded(self) -> None:
        result = sanitize_url("https://example.com/s?q=a%20b&x=%26")
        self.assertEqual(result.query, (("q", "a b"), ("x", "&")))
        self.assertEqual(result.url, "https://example.com/s?q=a+b&x=%26")

    def test_dot_segments(self) -> None:
        cases = {
            "https://example.com/../../a": "/a",
            "https://example.com/a/b/..": "/a/",
            "https://example.com/a/.": "/a/",
            "https://example.com/a//b": "/a//b",
            "https://example.com": "/",
        }
        for url, path in cases.items():
            with self.subTest(url=url):
                self.assertEqual(sanitize_url(url).path, path)

    def test_public_ip_hosts(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8443/x")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8443/x")

    def test_idna_host(self) -> None:
        self.assertEqual(sanitize_url("https://bücher.example/").host, "xn--bcher-kva.example")

    def test_boundary_length(self) -> None:
        policy = SanitizePolicy(max_length=20)
        self.assertEqual(sanitize_url("http://a.example/xyz", policy).path, "/xyz")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://a.example/xyzw", policy)

    def test_boundary_ports(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)
        for url in ("http://example.com:0/", "http://example.com:65536/", "http://example.com:x/"):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)


class TestSanitizeUrlRejections(unittest.TestCase):
    def test_rejects_invalid_inputs(self) -> None:
        bad = [
            "",
            "   ",
            "example.com",
            "//example.com/",
            "ftp://example.com/",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "http://",
            "http:///path",
            "http://exa mple.com/",
            "http://example.com/a b",
            "http://example.com/\x00",
            "http://example.com\\@evil.test/",
            "http://user:hunter2@example.com/",
            "http://@example.com/",
            "http://[::1/",
            "http://exa_mple.com/",
            "http://-bad.example/",
            "http://a..b/",
            "http://" + "a" * 64 + ".com/",
            "http://" + ("a" * 60 + ".") * 5 + "com/",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_rejects_non_string_url(self) -> None:
        for value in (None, 1, b"http://example.com/", ["http://example.com/"]):
            with self.subTest(value=value), self.assertRaises(UrlSanitizeError):
                sanitize_url(value)  # type: ignore[arg-type]

    def test_rejects_bad_policy_type(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_url("http://example.com/", {"reject_private": False})  # type: ignore[arg-type]

    def test_rejects_private_and_local_addresses(self) -> None:
        bad = [
            "http://127.0.0.1/",
            "http://10.0.0.5/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://[fc00::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost/",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaisesRegex(UrlSanitizeError, "not a public address"):
                sanitize_url(url)

    def test_rejects_ambiguous_numeric_hosts(self) -> None:
        for url in ("http://2130706433/", "http://127.1/", "http://0x7f.0.0.1/", "http://example.0x1/"):
            with self.subTest(url=url), self.assertRaisesRegex(UrlSanitizeError, "ambiguous numeric"):
                sanitize_url(url)

    def test_private_addresses_allowed_when_disabled(self) -> None:
        policy = SanitizePolicy(reject_private=False)
        self.assertEqual(sanitize_url("http://127.0.0.1:8000/", policy).url, "http://127.0.0.1:8000/")
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.1/", policy)


class TestPolicy(unittest.TestCase):
    def test_exact_allowlist(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"Example.com."}))
        self.assertEqual(policy.allowed_hosts, frozenset({"example.com"}))
        self.assertEqual(sanitize_url("https://EXAMPLE.com/", policy).host, "example.com")
        for url in ("https://api.example.com/", "https://example.com.evil.test/", "https://badexample.com/"):
            with self.subTest(url=url), self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
                sanitize_url(url, policy)

    def test_subdomain_allowlist(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"example.com"}), allow_subdomains=True)
        self.assertTrue(policy.permits_host("example.com"))
        self.assertTrue(policy.permits_host("a.b.example.com"))
        self.assertFalse(policy.permits_host("badexample.com"))
        self.assertEqual(sanitize_url("https://api.example.com/", policy).host, "api.example.com")

    def test_allowlist_cannot_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"127.0.0.1"}))
        with self.assertRaisesRegex(UrlSanitizeError, "not a public address"):
            sanitize_url("http://127.0.0.1/", policy)

    def test_scheme_restriction(self) -> None:
        policy = SanitizePolicy(allowed_schemes=frozenset({"https"}))
        self.assertEqual(sanitize_url("https://example.com/", policy).scheme, "https")
        with self.assertRaisesRegex(UrlSanitizeError, "scheme"):
            sanitize_url("http://example.com/", policy)

    def test_rejects_invalid_policies(self) -> None:
        bad = [
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": frozenset()},
            {"allowed_hosts": frozenset({"bad host"})},
            {"allowed_hosts": [3]},
            {"allowed_hosts": 5},
            {"allowed_schemes": frozenset()},
            {"allowed_schemes": frozenset({"ftp"})},
            {"allowed_schemes": "https"},
            {"allow_subdomains": 1},
            {"reject_private": "yes"},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": 10.5},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)  # type: ignore[arg-type]


class TestSanitizeUrls(unittest.TestCase):
    def test_empty_batch(self) -> None:
        report = sanitize_urls([])
        self.assertEqual((report.accepted, report.rejected), ((), ()))

    def test_sorts_dedupes_and_collects_rejections(self) -> None:
        report = sanitize_urls(
            [
                "https://b.example/?y=1&x=2",
                None,
                "https://a.example/",
                "HTTPS://B.example/?x=2&y=1#top",
                "http://10.0.0.1/",
                "",
            ]
        )
        self.assertEqual(
            [result.url for result in report.accepted],
            ["https://a.example/", "https://b.example/?x=2&y=1"],
        )
        self.assertEqual([rejection.index for rejection in report.rejected], [1, 4, 5])
        self.assertIsInstance(report.rejected[0], Rejection)
        self.assertIsNone(report.rejected[0].value)
        self.assertIn("must be a str", report.rejected[0].reason)
        self.assertIn("not a public address", report.rejected[1].reason)
        self.assertEqual(report.rejected[2].reason, "url is empty")

    def test_order_independent(self) -> None:
        urls = ["https://c.example/", "https://a.example/", "https://b.example/"]
        self.assertEqual(sanitize_urls(urls).accepted, sanitize_urls(reversed(urls)).accepted)

    def test_applies_policy(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"a.example"}))
        report = sanitize_urls(["https://a.example/", "https://b.example/"], policy)
        self.assertEqual([result.host for result in report.accepted], ["a.example"])
        self.assertEqual(len(report.rejected), 1)

    def test_rejects_non_iterable_batch(self) -> None:
        for value in ("https://a.example/", b"x", None, 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_urls(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
