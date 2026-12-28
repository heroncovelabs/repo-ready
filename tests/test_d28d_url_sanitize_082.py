import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_082 import (
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


class TestNormalization(unittest.TestCase):
    def test_full_normalization(self) -> None:
        result = sanitize_url("  HTTPS://Example.COM:443/a/b?z=1&a=2&a=1#frag  ")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com/a/b?a=1&a=2&z=1",
                scheme="https",
                host="example.com",
                port=None,
                path="/a/b",
                query=(("a", "1"), ("a", "2"), ("z", "1")),
            ),
        )

    def test_empty_path_becomes_slash(self) -> None:
        self.assertEqual(sanitize_url("http://example.com").url, "http://example.com/")

    def test_non_default_port_kept(self) -> None:
        result = sanitize_url("http://example.com:8080/x")
        self.assertEqual((result.port, result.url), (8080, "http://example.com:8080/x"))

    def test_http_default_port_dropped(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:80/").url, "http://example.com/")

    def test_https_port_80_kept(self) -> None:
        self.assertEqual(sanitize_url("https://example.com:80/").port, 80)

    def test_max_port_boundary(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)

    def test_trailing_dot_removed(self) -> None:
        self.assertEqual(sanitize_url("http://example.com./").host, "example.com")

    def test_blank_query_values_and_encoding(self) -> None:
        result = sanitize_url("http://example.com/?b=&a=x%20y&c=%26")
        self.assertEqual(result.query, (("a", "x y"), ("b", ""), ("c", "&")))
        self.assertEqual(result.url, "http://example.com/?a=x%20y&b=&c=%26")

    def test_empty_query_dropped(self) -> None:
        self.assertEqual(sanitize_url("http://example.com/p?").url, "http://example.com/p")

    def test_idna_host(self) -> None:
        self.assertEqual(sanitize_url("http://bücher.example/").host, "xn--bcher-kva.example")

    def test_public_ipv4_and_ipv6(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860:0::8888]:8443/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8443/")

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("http://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.url = "x"  # type: ignore[misc]

    def test_deterministic(self) -> None:
        raw = "http://example.com/?b=2&a=1&c=3"
        self.assertEqual(sanitize_url(raw), sanitize_url(raw))
        self.assertEqual(
            sanitize_url("http://example.com/?c=3&a=1&b=2").url,
            sanitize_url(raw).url,
        )


class TestAllowlist(unittest.TestCase):
    def test_exact_match(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com",))
        self.assertEqual(sanitize_url("http://EXAMPLE.com/", policy).host, "example.com")
        with self.assertRaisesRegex(UrlSanitizeError, "not allowed"):
            sanitize_url("http://api.example.com/", policy)

    def test_wildcard_matches_subdomains_only(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("*.example.com",))
        self.assertEqual(sanitize_url("http://a.b.example.com/", policy).host, "a.b.example.com")
        for raw in ("http://example.com/", "http://badexample.com/"):
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError):
                sanitize_url(raw, policy)

    def test_allowlist_normalized_and_sorted(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("b.com", "A.com", "a.com."))
        self.assertEqual(policy.allowed_hosts, ("a.com", "b.com"))

    def test_allowlist_does_not_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.0.0.1/", policy)

    def test_invalid_policy(self) -> None:
        for kwargs in ({"allowed_hosts": ("",)}, {"allowed_hosts": ("*.",)},
                       {"allowed_hosts": ("bad host",)}, {"max_length": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)
        for kwargs in ({"allowed_hosts": ["a.com"]}, {"allowed_hosts": (1,)},
                       {"allow_private": 1}, {"max_length": True}, {"max_length": "9"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                SanitizePolicy(**kwargs)


class TestSsrf(unittest.TestCase):
    def test_private_and_reserved_addresses_rejected(self) -> None:
        hosts = (
            "127.0.0.1", "10.0.0.1", "172.16.5.4", "192.168.1.1", "169.254.169.254",
            "0.0.0.0", "100.64.0.1", "224.0.0.1", "[::1]", "[fd00::1]", "[fe80::1]",
            "[::ffff:127.0.0.1]", "localhost", "api.localhost",
        )
        for host in hosts:
            with self.subTest(host=host), self.assertRaises(UrlSanitizeError):
                sanitize_url(f"http://{host}/")

    def test_ambiguous_numeric_hosts_rejected(self) -> None:
        for host in ("2130706433", "127.1", "0x7f.0.0.1", "0177.0.0.1"):
            with self.subTest(host=host), self.assertRaisesRegex(UrlSanitizeError, "numeric"):
                sanitize_url(f"http://{host}/")

    def test_allow_private(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(sanitize_url("http://localhost:8000/", policy).port, 8000)
        self.assertEqual(sanitize_url("http://[::1]/", policy).url, "http://[::1]/")


class TestInvalidInput(unittest.TestCase):
    def test_non_string(self) -> None:
        for value in (None, b"http://example.com/", 42):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)  # type: ignore[arg-type]

    def test_malformed_urls(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "ftp://example.com/": "scheme",
            "javascript:alert(1)": "scheme",
            "example.com/path": "scheme",
            "http:///path": "no host",
            "http://user:hunter2@example.com/": "credentials",
            "http://@example.com/": "credentials",
            "http://example.com:99999/": "port",
            "http://example.com:0/": "port",
            "http://example.com:abc/": "port",
            "http://exa mple.com/": "whitespace",
            "http://example.com/\x00": "control",
            "http://example.com\\@evil.com/": "backslash",
            "http://-bad.com/": "invalid host",
            "http://under_score.com/": "invalid host",
            "http://" + "a" * 64 + ".com/": "invalid host",
            "http://[::1/": "malformed",
        }
        for raw, message in cases.items():
            with self.subTest(raw=raw), self.assertRaisesRegex(UrlSanitizeError, message):
                sanitize_url(raw)

    def test_length_boundary(self) -> None:
        policy = SanitizePolicy(max_length=30)
        exact = "http://example.com/" + "a" * 11
        self.assertEqual(len(exact), 30)
        self.assertEqual(sanitize_url(exact, policy).url, exact)
        with self.assertRaisesRegex(UrlSanitizeError, "exceeds 30"):
            sanitize_url(exact + "a", policy)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlSanitizeError, ValueError))


class TestBatch(unittest.TestCase):
    def test_empty_batch(self) -> None:
        self.assertEqual(sanitize_urls([]), ())

    def test_sorted_and_deduplicated(self) -> None:
        result = sanitize_urls(
            ["https://b.com/?y=1&x=2", "http://a.com", "HTTP://A.com/", "https://b.com/?x=2&y=1"]
        )
        self.assertEqual(
            [item.url for item in result],
            ["http://a.com/", "https://b.com/?x=2&y=1"],
        )

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, r"^entry 1: host is not allowed"):
            sanitize_urls(
                ["http://a.com/", "http://b.com/"], SanitizePolicy(allowed_hosts=("a.com",))
            )
        with self.assertRaisesRegex(TypeError, r"^entry 0: "):
            sanitize_urls([None])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_urls("http://a.com/")


if __name__ == "__main__":
    unittest.main()
