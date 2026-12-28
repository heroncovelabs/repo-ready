import unittest

from repo_ready.d28d_url_sanitize_052 import (
    BatchResult,
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_many,
    sanitize_url,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_returns_components(self) -> None:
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
        self.assertEqual(sanitize_url("https://example.com:443").url, "https://example.com/")
        self.assertEqual(sanitize_url("http://example.com:443").url, "http://example.com:443/")

    def test_query_sorted_by_key_then_value(self) -> None:
        result = sanitize_url("https://example.com/?b=2&a=9&b=1&empty=&a=1")
        self.assertEqual(result.query, (("a", "1"), ("a", "9"), ("b", "1"), ("b", "2"), ("empty", "")))
        self.assertEqual(result.url, "https://example.com/?a=1&a=9&b=1&b=2&empty=")

    def test_query_values_are_reencoded(self) -> None:
        result = sanitize_url("https://example.com/?q=a+b&x=%2F")
        self.assertEqual(result.query, (("q", "a b"), ("x", "/")))
        self.assertEqual(result.url, "https://example.com/?q=a%20b&x=%2F")

    def test_dot_segments_resolved(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a/./b/../c").path, "/a/c")
        self.assertEqual(sanitize_url("https://example.com/../../x").path, "/x")
        self.assertEqual(sanitize_url("https://example.com/a/b/..").path, "/a/")
        self.assertEqual(sanitize_url("https://example.com/a/").path, "/a/")

    def test_percent_encoding_normalized(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a%2fb").path, "/a%2Fb")
        self.assertEqual(sanitize_url("https://example.com/café").path, "/caf%C3%A9")
        self.assertEqual(sanitize_url("https://example.com/100%").path, "/100%25")

    def test_trailing_dot_and_whitespace_trimmed(self) -> None:
        self.assertEqual(sanitize_url("  https://example.com./  ").url, "https://example.com/")

    def test_idna_host(self) -> None:
        self.assertEqual(sanitize_url("https://bücher.example/").host, "xn--bcher-kva.example")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8080/")

    def test_idempotent(self) -> None:
        first = sanitize_url("HTTP://Example.com/a/../b?y=2&x=1#top").url
        self.assertEqual(sanitize_url(first).url, first)


class TestSanitizeUrlRejections(unittest.TestCase):
    def assert_rejected(self, url: str, policy: SanitizePolicy | None = None) -> None:
        with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
            sanitize_url(url, policy)

    def test_empty_and_malformed(self) -> None:
        for url in ("", "   ", "example.com", "//example.com", "http://", "http:///path", "http://[::1"):
            self.assert_rejected(url)

    def test_bad_schemes(self) -> None:
        for url in ("ftp://example.com/", "javascript:alert(1)", "file:///etc/passwd", "data:text/plain,hi"):
            self.assert_rejected(url)

    def test_forbidden_characters(self) -> None:
        for url in ("https://exa mple.com/", "https://example.com/a\nb", "https://example.com\\@evil.com/", "https://e\x00.com"):
            self.assert_rejected(url)

    def test_credentials(self) -> None:
        for url in ("https://user@example.com/", "https://user:hunter2@example.com/", "https://@example.com/"):
            self.assert_rejected(url)

    def test_ports(self) -> None:
        for url in ("https://example.com:0/", "https://example.com:65536/", "https://example.com:abc/"):
            self.assert_rejected(url)
        self.assertEqual(sanitize_url("https://example.com:65535/").port, 65535)
        self.assertEqual(sanitize_url("https://example.com:1/").port, 1)

    def test_invalid_hosts(self) -> None:
        for url in ("https://-bad.com/", "https://bad-.com/", "https://a..b/", "https://under_score.com/", "https://[gg::1]/"):
            self.assert_rejected(url)

    def test_host_length_boundary(self) -> None:
        label = "a" * 63
        self.assertEqual(sanitize_url(f"https://{label}.com/").host, f"{label}.com")
        self.assert_rejected(f"https://{'a' * 64}.com/")
        host = ".".join([label] * 3 + ["a" * 61])
        self.assertEqual(len(host), 253)
        self.assertEqual(sanitize_url(f"https://{host}/").host, host)
        self.assert_rejected(f"https://{host}a/")

    def test_max_length_boundary(self) -> None:
        policy = SanitizePolicy(max_length=30)
        url = "https://example.com/" + "a" * 10
        self.assertEqual(len(url), 30)
        self.assertEqual(sanitize_url(url, policy).url, url)
        self.assert_rejected(url + "a", policy)

    def test_private_addresses_rejected(self) -> None:
        for url in (
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0/",
            "http://100.64.0.1/",
            "http://224.0.0.1/",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://[fc00::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:10.0.0.1]/",
            "http://localhost/",
            "http://LOCALHOST./",
            "http://api.localhost/",
        ):
            self.assert_rejected(url)

    def test_ambiguous_numeric_hosts_rejected(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        for url in ("http://2130706433/", "http://0x7f.1/", "http://127.1/", "http://0177.0.0.1/", "http://1.2.3.4.5/"):
            self.assert_rejected(url, policy)

    def test_allow_private(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(sanitize_url("http://127.0.0.1:8000/", policy).url, "http://127.0.0.1:8000/")
        self.assertEqual(sanitize_url("http://[::1]/", policy).url, "http://[::1]/")
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")

    def test_type_errors(self) -> None:
        for value in (None, b"https://example.com", 42):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sanitize_url("https://example.com/", {"allow_private": True})  # type: ignore[arg-type]


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com", "*.cdn.example.org"))
        self.assertEqual(sanitize_url("https://EXAMPLE.com/", policy).host, "example.com")
        self.assertEqual(sanitize_url("https://a.b.cdn.example.org/", policy).host, "a.b.cdn.example.org")
        for url in ("https://www.example.com/", "https://cdn.example.org/", "https://evilcdn.example.org/", "https://example.com.evil/"):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_allowlist_does_not_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1", "localhost"))
        for url in ("http://127.0.0.1/", "http://localhost/"):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_entries_normalized_and_sorted(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("b.com", " A.com ", "a.com", "*.Bücher.example"))
        self.assertEqual(policy.allowed_hosts, ("*.xn--bcher-kva.example", "a.com", "b.com"))

    def test_scheme_restriction(self) -> None:
        policy = SanitizePolicy(allowed_schemes=("https",))
        self.assertEqual(sanitize_url("https://example.com/", policy).scheme, "https")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com/", policy)


class TestPolicyValidation(unittest.TestCase):
    def test_rejects_bad_policies(self) -> None:
        cases = [
            {"allowed_hosts": ["example.com"]},
            {"allowed_hosts": ("",)},
            {"allowed_hosts": (None,)},
            {"allowed_hosts": ("bad host",)},
            {"allowed_hosts": ("*.",)},
            {"allowed_schemes": ()},
            {"allowed_schemes": ("ftp",)},
            {"allowed_schemes": "https"},
            {"allow_private": 1},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": 1.5},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)


class TestSanitizeMany(unittest.TestCase):
    def test_sorted_unique_accepted_and_ordered_rejections(self) -> None:
        result = sanitize_many(
            [
                "https://b.example/",
                "http://127.0.0.1/",
                "HTTPS://A.example/?y=1&x=2",
                None,
                "https://a.example/?x=2&y=1#f",
                "https://b.example:443/",
                "",
            ]
        )
        self.assertEqual(result.accepted, ("https://a.example/?x=2&y=1", "https://b.example/"))
        self.assertEqual([r.index for r in result.rejected], [1, 3, 6])
        self.assertEqual(result.rejected[1], Rejection(3, "None", "url must be a string"))
        self.assertIn("private", result.rejected[0].reason)

    def test_empty_input(self) -> None:
        self.assertEqual(sanitize_many([]), BatchResult(accepted=(), rejected=()))

    def test_uses_policy(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("a.example",))
        result = sanitize_many(("https://a.example/", "https://b.example/"), policy)
        self.assertEqual(result.accepted, ("https://a.example/",))
        self.assertEqual(result.rejected, (Rejection(1, "https://b.example/", "host not in allowlist: b.example"),))

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_many("https://example.com/")

    def test_deterministic(self) -> None:
        urls = ["https://c.example/", "https://a.example/", "https://b.example/"]
        self.assertEqual(sanitize_many(urls), sanitize_many(reversed(urls)))
        self.assertEqual(sanitize_many(urls).accepted, tuple(sorted(urls)))


if __name__ == "__main__":
    unittest.main()
