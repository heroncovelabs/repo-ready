import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_042 import (
    DEFAULT_MAX_LENGTH,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


class TestNormalization(unittest.TestCase):
    def test_full_result(self) -> None:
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

    def test_empty_path_becomes_root(self) -> None:
        self.assertEqual(sanitize_url("http://example.com").url, "http://example.com/")

    def test_default_ports_dropped(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:80/").url, "http://example.com/")
        self.assertEqual(sanitize_url("https://example.com:443/").port, None)
        self.assertEqual(sanitize_url("http://example.com:443/").url, "http://example.com:443/")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)

    def test_trailing_dot_removed(self) -> None:
        self.assertEqual(sanitize_url("http://example.com./").host, "example.com")

    def test_idna_host(self) -> None:
        self.assertEqual(sanitize_url("http://bücher.example/").host, "xn--bcher-kva.example")

    def test_dot_segments_resolved(self) -> None:
        cases = {
            "http://e.com/a/./b/../c": "/a/c",
            "http://e.com/a/b/..": "/a/",
            "http://e.com/../../x": "/x",
            "http://e.com/a/b/": "/a/b/",
        }
        for raw, path in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_url(raw).path, path)

    def test_path_escapes_preserved_and_unsafe_chars_encoded(self) -> None:
        self.assertEqual(sanitize_url("http://e.com/a%2Fb/<x>").path, "/a%2Fb/%3Cx%3E")

    def test_query_sorted_by_key_then_value(self) -> None:
        result = sanitize_url("http://e.com/?b=2&a=9&b=1&flag")
        self.assertEqual(result.query, (("a", "9"), ("b", "1"), ("b", "2"), ("flag", "")))
        self.assertEqual(result.url, "http://e.com/?a=9&b=1&b=2&flag=")

    def test_query_values_reencoded(self) -> None:
        result = sanitize_url("http://e.com/?q=a+b&x=%26")
        self.assertEqual(result.query, (("q", "a b"), ("x", "&")))
        self.assertEqual(result.url, "http://e.com/?q=a%20b&x=%26")

    def test_empty_query_and_fragment_dropped(self) -> None:
        self.assertEqual(sanitize_url("http://e.com/p?#").url, "http://e.com/p")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8080/")

    def test_idempotent(self) -> None:
        first = sanitize_url("HTTP://Example.com:80/a/../b?y=2&x=1#f")
        self.assertEqual(sanitize_url(first.url), first)

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("http://e.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.url = "http://other/"  # type: ignore[misc]


class TestSsrf(unittest.TestCase):
    def assert_rejected(self, raw: str, message: str) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url(raw)
        self.assertIn(message, str(ctx.exception))

    def test_private_and_reserved_addresses(self) -> None:
        for host in (
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.0.1",
            "224.0.0.1",
            "[::1]",
            "[::]",
            "[fe80::1]",
            "[fc00::1]",
            "[::ffff:127.0.0.1]",
            "[ff02::1]",
        ):
            with self.subTest(host=host):
                self.assert_rejected(f"http://{host}/", "private or reserved")

    def test_ambiguous_numeric_hosts(self) -> None:
        for host in ("127.1", "2130706433", "0x7f.0.0.1", "0177.0.0.1", "1.2.3.4.5"):
            with self.subTest(host=host):
                self.assert_rejected(f"http://{host}/", "ambiguous numeric")

    def test_localhost_names(self) -> None:
        self.assert_rejected("http://localhost/", "local address")
        self.assert_rejected("http://LOCALHOST./", "local address")
        self.assert_rejected("http://api.localhost:8080/", "local address")

    def test_allow_private_policy(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(sanitize_url("http://127.0.0.1:8080/", policy).port, 8080)
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")
        self.assertEqual(sanitize_url("http://[::1]/", policy).url, "http://[::1]/")

    def test_numeric_hosts_rejected_even_when_private_allowed(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.1/", SanitizePolicy(allow_private=True))


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard_entries(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"Example.com", "*.cdn.example"}))
        self.assertEqual(policy.allowed_hosts, frozenset({"example.com", "*.cdn.example"}))
        self.assertEqual(sanitize_url("http://EXAMPLE.com/", policy).host, "example.com")
        self.assertEqual(sanitize_url("http://a.b.cdn.example/", policy).host, "a.b.cdn.example")
        for raw in (
            "http://cdn.example/",
            "http://www.example.com/",
            "http://evilcdn.example/",
            "http://example.com.evil/",
        ):
            with self.subTest(raw=raw), self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
                sanitize_url(raw, policy)

    def test_allowlist_does_not_bypass_ssrf_checks(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"127.0.0.1"}))
        with self.assertRaisesRegex(UrlSanitizeError, "private"):
            sanitize_url("http://127.0.0.1/", policy)

    def test_allowlist_applies_with_allow_private(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"localhost"}), allow_private=True)
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")
        with self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
            sanitize_url("http://10.0.0.1/", policy)

    def test_idna_allowlist_entry(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"bücher.example"}))
        result = sanitize_url("http://xn--bcher-kva.example/", policy)
        self.assertEqual(result.host, "xn--bcher-kva.example")


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, raw: str, message: str) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url(raw)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string(self) -> None:
        for value in (None, b"http://e.com/", 42):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)  # type: ignore[arg-type]

    def test_empty(self) -> None:
        self.assert_rejected("", "empty")

    def test_length_boundary(self) -> None:
        prefix = "http://e.com/"
        exact = prefix + "a" * (DEFAULT_MAX_LENGTH - len(prefix))
        self.assertEqual(sanitize_url(exact).url, exact)
        self.assert_rejected(exact + "a", f"exceeds {DEFAULT_MAX_LENGTH}")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://e.com/", SanitizePolicy(max_length=12))

    def test_bad_characters(self) -> None:
        for raw in (
            " http://e.com/",
            "http://e.com/a b",
            "http://e.com/\n",
            "http://e.com\\@evil/",
            "http://e.com/\x7f",
        ):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "whitespace, control or backslash")

    def test_schemes(self) -> None:
        for raw in (
            "ftp://e.com/",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "//e.com/",
            "e.com/path",
        ):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "scheme")

    def test_credentials(self) -> None:
        self.assert_rejected("http://user:hunter2@e.com/", "credentials")
        self.assert_rejected("http://@e.com/", "credentials")

    def test_missing_host(self) -> None:
        for raw in ("http://", "http:///path", "http://:8080/"):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "no host")

    def test_bad_ports(self) -> None:
        self.assert_rejected("http://e.com:0/", "port")
        for raw in ("http://e.com:65536/", "http://e.com:abc/", "http://e.com:-1/"):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "malformed")

    def test_malformed_ipv6(self) -> None:
        self.assert_rejected("http://[::1/", "malformed")

    def test_invalid_domain_names(self) -> None:
        too_long_label = "a" * 64 + ".com"
        too_long_host = "x." * 127 + "com"
        for host in ("-bad.com", "bad-.com", "a..b", "under_score.com", too_long_label, too_long_host):
            with self.subTest(host=host):
                self.assert_rejected(f"http://{host}/", "valid domain")

    def test_label_length_boundary(self) -> None:
        host = "a" * 63 + ".com"
        self.assertEqual(sanitize_url(f"http://{host}/").host, host)


class TestPolicyValidation(unittest.TestCase):
    def test_invalid_policy_values(self) -> None:
        with self.assertRaises(TypeError):
            SanitizePolicy(allowed_hosts="example.com")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SanitizePolicy(allowed_hosts=frozenset({1}))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SanitizePolicy(allow_private="yes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SanitizePolicy(max_length=True)
        with self.assertRaises(ValueError):
            SanitizePolicy(max_length=0)

    def test_invalid_allowlist_entry(self) -> None:
        for entry in ("", "*.", "bad host", "-x.com"):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, "invalid allowed"):
                SanitizePolicy(allowed_hosts=frozenset({entry}))

    def test_minimum_max_length(self) -> None:
        self.assertEqual(SanitizePolicy(max_length=1).max_length, 1)


class TestSanitizeUrls(unittest.TestCase):
    def test_empty_iterable(self) -> None:
        self.assertEqual(sanitize_urls([]), ())

    def test_sorted_and_deduplicated(self) -> None:
        raws = [
            "http://b.com/?y=1&x=2",
            "HTTP://A.com",
            "http://b.com:80/?x=2&y=1",
            "http://a.com/",
        ]
        results = sanitize_urls(raws)
        self.assertEqual([r.url for r in results], ["http://a.com/", "http://b.com/?x=2&y=1"])
        self.assertEqual(sanitize_urls(reversed(raws)), results)

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, r"^url at index 1: url host is a private"):
            sanitize_urls(["http://a.com/", "http://10.0.0.1/"])

    def test_policy_forwarded(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"a.com"}))
        with self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
            sanitize_urls(["http://a.com/", "http://b.com/"], policy)

    def test_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_urls("http://a.com/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
