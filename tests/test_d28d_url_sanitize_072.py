import unittest

from repo_ready.d28d_url_sanitize_072 import (
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


class TestSanitizeUrlNormalization(unittest.TestCase):
    def test_happy_path_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com:8443/a/b?a=2&z=1",
                scheme="https",
                host="example.com",
                port=8443,
                path="/a/b",
                query=(("a", "2"), ("z", "1")),
            ),
        )

    def test_default_ports_and_empty_path(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:80").url, "http://example.com/")
        self.assertEqual(sanitize_url("https://example.com:443/").url, "https://example.com/")
        self.assertEqual(sanitize_url("http://example.com:443/").url, "http://example.com:443/")

    def test_query_sorted_by_key_then_value(self) -> None:
        result = sanitize_url("https://example.com/?b=2&a=9&b=1&empty=&a=1")
        self.assertEqual(result.query, (("a", "1"), ("a", "9"), ("b", "1"), ("b", "2"), ("empty", "")))
        self.assertEqual(result.url, "https://example.com/?a=1&a=9&b=1&b=2&empty=")

    def test_query_is_reencoded(self) -> None:
        result = sanitize_url("https://example.com/?q=a+b&x=%2F")
        self.assertEqual(result.query, (("q", "a b"), ("x", "/")))
        self.assertEqual(result.url, "https://example.com/?q=a%20b&x=%2F")

    def test_dot_segments_resolved(self) -> None:
        cases = {
            "https://example.com/a/./b/../c": "/a/c",
            "https://example.com/../../etc": "/etc",
            "https://example.com/a/b/..": "/a/",
            "https://example.com/a/": "/a/",
            "https://example.com/..": "/",
        }
        for url, path in cases.items():
            with self.subTest(url=url):
                self.assertEqual(sanitize_url(url).path, path)

    def test_host_normalization(self) -> None:
        self.assertEqual(sanitize_url("https://Example.com./").host, "example.com")
        self.assertEqual(sanitize_url("https://bücher.de/").host, "xn--bcher-kva.de")

    def test_surrounding_whitespace_stripped(self) -> None:
        self.assertEqual(sanitize_url("  https://example.com  ").url, "https://example.com/")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8080/")

    def test_is_deterministic(self) -> None:
        url = "https://Example.com/x?b=1&a=2"
        self.assertEqual(sanitize_url(url), sanitize_url(url))


class TestSanitizeUrlRejections(unittest.TestCase):
    def assert_rejected(self, url: object, policy: SanitizePolicy | None = None) -> None:
        with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
            sanitize_url(url, policy)  # type: ignore[arg-type]

    def test_rejects_non_strings_and_empty(self) -> None:
        for url in (None, 1, b"https://example.com", ["https://example.com"], "", "   "):
            self.assert_rejected(url)

    def test_rejects_bad_schemes(self) -> None:
        for url in ("ftp://example.com", "javascript:alert(1)", "file:///etc/passwd", "example.com", "//example.com"):
            self.assert_rejected(url)

    def test_rejects_malformed(self) -> None:
        for url in (
            "https://",
            "https:///path",
            "https://exa mple.com",
            "https://example.com/\x00",
            "https://example.com\\@evil.com",
            "https://[::1",
            "https://example.com:99999/",
            "https://example.com:abc/",
            "https://example.com:0/",
            "https://-bad-.com/",
            "https://exa_mple.com/",
            "https://" + "a" * 64 + ".com/",
            "https://" + ".".join(["a" * 63] * 4) + ".com/",
        ):
            self.assert_rejected(url)

    def test_rejects_credentials(self) -> None:
        self.assert_rejected("https://user:hunter2@example.com/")
        self.assert_rejected("https://user@example.com/")

    def test_rejects_private_and_reserved_addresses(self) -> None:
        for url in (
            "http://127.0.0.1/",
            "http://10.0.0.1/",
            "http://172.16.5.4/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/",
            "http://100.64.0.1/",
            "http://224.0.0.1/",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://[fc00::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://127.1/",
        ):
            self.assert_rejected(url)

    def test_allow_private_permits_internal_hosts(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(sanitize_url("http://127.0.0.1:8000/", policy).url, "http://127.0.0.1:8000/")
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")
        self.assertEqual(sanitize_url("http://[::1]/", policy).url, "http://[::1]/")

    def test_max_length_boundary(self) -> None:
        url = "https://example.com/"
        policy = SanitizePolicy(max_length=len(url))
        self.assertEqual(sanitize_url(url, policy).url, url)
        self.assert_rejected(url + "x", policy)

    def test_rejects_bad_policy_argument(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com", {"allow_private": True})  # type: ignore[arg-type]


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard_matching(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"Example.com", "*.cdn.example.org"}))
        self.assertEqual(sanitize_url("https://example.com/", policy).host, "example.com")
        self.assertEqual(sanitize_url("https://a.b.cdn.example.org/", policy).host, "a.b.cdn.example.org")
        for url in (
            "https://www.example.com/",
            "https://cdn.example.org/",
            "https://evilexample.com/",
            "https://example.com.evil.net/",
            "https://xcdn.example.org/",
        ):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_allowlist_does_not_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"127.0.0.1", "localhost"}))
        for url in ("http://127.0.0.1/", "http://localhost/"):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_allowlist_entries_are_normalized(self) -> None:
        policy = SanitizePolicy(allowed_hosts=["Bücher.DE.", "*.Example.com"])
        self.assertEqual(policy.allowed_hosts, frozenset({"xn--bcher-kva.de", "*.example.com"}))
        self.assertEqual(sanitize_url("https://bücher.de/", policy).host, "xn--bcher-kva.de")

    def test_rejects_invalid_policies(self) -> None:
        for kwargs in (
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": 5},
            {"allowed_hosts": [""]},
            {"allowed_hosts": ["*."]},
            {"allowed_hosts": [None]},
            {"allowed_hosts": ["bad host"]},
            {"allowed_hosts": ["*.10.0.0.1"]},
            {"allow_private": 1},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": "10"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)  # type: ignore[arg-type]


class TestSanitizeUrls(unittest.TestCase):
    def test_partitions_dedupes_and_sorts(self) -> None:
        report = sanitize_urls(
            [
                "https://b.example.com/",
                None,
                "https://A.example.com/?y=1&x=2",
                "http://127.0.0.1/",
                "https://b.example.com:443",
                "https://a.example.com/?x=2&y=1",
            ]
        )
        self.assertEqual(
            [item.url for item in report.accepted],
            ["https://a.example.com/?x=2&y=1", "https://b.example.com/"],
        )
        self.assertEqual([(r.index, r.value) for r in report.rejected], [(1, None), (3, "http://127.0.0.1/")])
        self.assertTrue(all(isinstance(r, Rejection) and r.reason for r in report.rejected))

    def test_empty_input(self) -> None:
        report = sanitize_urls([])
        self.assertEqual((report.accepted, report.rejected), ((), ()))

    def test_applies_policy(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"example.com"}))
        report = sanitize_urls(iter(["https://example.com/", "https://other.com/"]), policy)
        self.assertEqual([item.host for item in report.accepted], ["example.com"])
        self.assertEqual(report.rejected[0].reason, "host not in allowlist: other.com")

    def test_rejects_non_iterable(self) -> None:
        for urls in ("https://example.com", b"x", None, 3):
            with self.subTest(urls=urls), self.assertRaises(UrlSanitizeError):
                sanitize_urls(urls)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
