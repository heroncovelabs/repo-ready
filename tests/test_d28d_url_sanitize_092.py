import unittest

from repo_ready.d28d_url_sanitize_092 import (
    BatchResult,
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_many,
    sanitize_url,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_full_normalization(self) -> None:
        result = sanitize_url("  HTTPS://Example.COM.:443/a/./b/../c?z=1&a=2&a=1#frag  ")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com/a/c?a=1&a=2&z=1",
                scheme="https",
                host="example.com",
                port=None,
                path="/a/c",
                query=(("a", "1"), ("a", "2"), ("z", "1")),
            ),
        )

    def test_empty_path_becomes_root(self) -> None:
        self.assertEqual(sanitize_url("http://example.com").url, "http://example.com/")

    def test_non_default_port_is_kept(self) -> None:
        result = sanitize_url("http://example.com:8080/x")
        self.assertEqual((result.port, result.url), (8080, "http://example.com:8080/x"))
        self.assertEqual(sanitize_url("https://example.com:80/").url, "https://example.com:80/")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)

    def test_query_encoding_and_blank_values(self) -> None:
        result = sanitize_url("http://example.com/?b=&a=hello+world&c=%2F")
        self.assertEqual(result.query, (("a", "hello world"), ("b", ""), ("c", "/")))
        self.assertEqual(result.url, "http://example.com/?a=hello%20world&b=&c=%2F")

    def test_dot_segments(self) -> None:
        cases = {
            "http://example.com/..": "/",
            "http://example.com/a/b/..": "/a/",
            "http://example.com/a/./": "/a/",
            "http://example.com/../../x": "/x",
            "http://example.com/a//b": "/a//b",
        }
        for raw, path in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_url(raw).path, path)

    def test_idna_host(self) -> None:
        self.assertEqual(sanitize_url("http://bücher.example/").host, "xn--bcher-kva.example")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860::8888]:8443/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8443/")

    def test_is_deterministic(self) -> None:
        raw = "http://example.com/?b=2&a=1"
        self.assertEqual(sanitize_url(raw), sanitize_url(raw))
        self.assertEqual(sanitize_url(raw).url, sanitize_url("http://example.com/?a=1&b=2").url)


class TestAllowlist(unittest.TestCase):
    def test_exact_match(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com.",))
        self.assertEqual(policy.allowed_hosts, ("example.com",))
        self.assertEqual(sanitize_url("http://EXAMPLE.com/", policy).host, "example.com")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://api.example.com/", policy)

    def test_subdomains(self) -> None:
        policy = SanitizePolicy(allowed_hosts=["example.com"], allow_subdomains=True)
        self.assertEqual(sanitize_url("http://a.b.example.com/", policy).host, "a.b.example.com")
        for raw in ("http://badexample.com/", "http://example.com.evil.net/"):
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError):
                sanitize_url(raw, policy)

    def test_policy_is_normalized_and_sorted(self) -> None:
        a = SanitizePolicy(allowed_hosts=("b.com", "A.com", "a.com"), allowed_schemes=("HTTPS",))
        b = SanitizePolicy(allowed_hosts=("a.com", "b.com"), allowed_schemes=("https",))
        self.assertEqual(a, b)
        self.assertEqual(a.allowed_hosts, ("a.com", "b.com"))

    def test_scheme_restriction(self) -> None:
        policy = SanitizePolicy(allowed_schemes=("https",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com/", policy)


class TestSsrfRejection(unittest.TestCase):
    def test_rejects_non_public_hosts(self) -> None:
        hosts = [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.4",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.0.1",
            "224.0.0.1",
            "[::1]",
            "[fe80::1]",
            "[fc00::1]",
            "[::ffff:127.0.0.1]",
            "localhost",
            "api.localhost",
            "127.1",
            "2130706433",
            "0x7f.0.0.1",
        ]
        for host in hosts:
            with self.subTest(host=host), self.assertRaises(UrlSanitizeError):
                sanitize_url(f"http://{host}/")

    def test_private_allowed_when_disabled(self) -> None:
        policy = SanitizePolicy(reject_private=False)
        self.assertEqual(sanitize_url("http://127.0.0.1:8000/", policy).host, "127.0.0.1")
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")

    def test_allowlist_does_not_bypass_ssrf(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.0.0.1/", policy)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_malformed_urls(self) -> None:
        bad = [
            "",
            "   ",
            "example.com",
            "ftp://example.com/",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "http://",
            "http:///path",
            "http://user:hunter2@example.com/",
            "http://user@example.com/",
            "http://exa mple.com/",
            "http://example.com/\nx",
            "http://example.com\\@evil.com/",
            "http://example.com:0/",
            "http://example.com:65536/",
            "http://example.com:abc/",
            "http://[::1/",
            "http://-bad-.com/",
            "http://under_score.com/",
            "http://" + "a" * 64 + ".com/",
            "http://" + ".".join(["a" * 63] * 4) + "/",
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError):
                sanitize_url(raw)

    def test_max_length_boundary(self) -> None:
        raw = "http://example.com/" + "a" * 11
        policy = SanitizePolicy(max_length=len(raw))
        self.assertEqual(sanitize_url(raw, policy).path, "/" + "a" * 11)
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(raw + "a", policy)

    def test_rejects_wrong_types(self) -> None:
        for value in (None, b"http://example.com/", 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)
        with self.assertRaises(TypeError):
            sanitize_url("http://example.com/", policy={"allowed_hosts": ()})

    def test_rejects_bad_policies(self) -> None:
        type_errors = [
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": (1,)},
            {"allow_subdomains": 1},
            {"reject_private": None},
            {"max_length": True},
            {"max_length": "10"},
        ]
        for kwargs in type_errors:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                SanitizePolicy(**kwargs)
        value_errors = [
            {"max_length": 0},
            {"allowed_schemes": ()},
            {"allowed_schemes": ("ftp",)},
            {"allowed_hosts": ("",)},
            {"allowed_hosts": ("bad host",)},
        ]
        for kwargs in value_errors:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlSanitizeError, ValueError))


class TestSanitizeMany(unittest.TestCase):
    def test_empty_batch(self) -> None:
        self.assertEqual(sanitize_many([]), BatchResult(accepted=(), rejected=()))

    def test_sorts_dedupes_and_reports_rejections(self) -> None:
        result = sanitize_many(
            [
                "https://b.example/?y=2&x=1",
                None,
                "http://a.example/",
                "https://B.example/?x=1&y=2#top",
                "http://10.0.0.1/",
            ]
        )
        self.assertEqual(
            [item.url for item in result.accepted],
            ["http://a.example/", "https://b.example/?x=1&y=2"],
        )
        self.assertEqual(
            result.rejected,
            (
                Rejection(index=1, value=None, reason="url must be a string"),
                Rejection(index=4, value="http://10.0.0.1/", reason="non-public address not allowed: '10.0.0.1'"),
            ),
        )

    def test_applies_policy_and_accepts_generators(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("a.example",))
        result = sanitize_many((raw for raw in ["http://a.example/", "http://b.example/"]), policy)
        self.assertEqual([item.host for item in result.accepted], ["a.example"])
        self.assertEqual([item.index for item in result.rejected], [1])

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_many("http://example.com/")


if __name__ == "__main__":
    unittest.main()
