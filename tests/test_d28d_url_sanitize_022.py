import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_022 import (
    DEFAULT_MAX_LENGTH,
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    SanitizeReport,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


def url(raw: str, policy: SanitizePolicy | None = None) -> str:
    return sanitize_url(raw, policy).url


class TestNormalization(unittest.TestCase):
    def test_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl("https", "example.com", 8443, "/a/b", (("a", "2"), ("z", "1"))),
        )
        self.assertEqual(result.url, "https://example.com:8443/a/b?a=2&z=1")

    def test_default_ports_are_dropped(self) -> None:
        self.assertEqual(url("http://example.com:80/"), "http://example.com/")
        self.assertEqual(url("https://example.com:443/"), "https://example.com/")
        self.assertEqual(url("http://example.com:443/"), "http://example.com:443/")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)
        self.assertIsNone(sanitize_url("http://example.com:/").port)

    def test_empty_path_becomes_root(self) -> None:
        self.assertEqual(url("https://example.com"), "https://example.com/")
        self.assertEqual(url("https://example.com?b=1"), "https://example.com/?b=1")

    def test_dot_segments(self) -> None:
        cases = {
            "http://example.com/a/./b/../c": "http://example.com/a/c",
            "http://example.com/a/..": "http://example.com/",
            "http://example.com/a/b/.": "http://example.com/a/b/",
            "http://example.com/../../x": "http://example.com/x",
            "http://example.com/a//b/": "http://example.com/a//b/",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(url(raw), expected)

    def test_query_sorting_and_encoding(self) -> None:
        self.assertEqual(
            url("http://example.com/?b=2&a=2&a=1&c=&d"),
            "http://example.com/?a=1&a=2&b=2&c=&d=",
        )
        self.assertEqual(url("http://example.com/?q=a+b&r=%26"), "http://example.com/?q=a+b&r=%26")
        self.assertEqual(url("http://example.com/?"), "http://example.com/")

    def test_fragment_dropped(self) -> None:
        self.assertEqual(url("http://example.com/p#section"), "http://example.com/p")

    def test_host_normalization(self) -> None:
        self.assertEqual(sanitize_url("http://WWW.Example.com./").host, "www.example.com")
        self.assertEqual(sanitize_url("http://bücher.example/").host, "xn--bcher-kva.example")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(url("http://8.8.8.8/"), "http://8.8.8.8/")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8080/")

    def test_idempotent(self) -> None:
        once = url("HTTP://Example.com:80/a/../b?y=2&x=1#f")
        self.assertEqual(url(once), once)

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("http://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.host = "evil.example"  # type: ignore[misc]


class TestSsrf(unittest.TestCase):
    def test_private_and_reserved_addresses_rejected(self) -> None:
        hosts = [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "[::1]",
            "[fe80::1]",
            "[fc00::1]",
            "[::ffff:127.0.0.1]",
            "localhost",
            "api.localhost",
        ]
        for host in hosts:
            with self.subTest(host=host):
                with self.assertRaisesRegex(UrlSanitizeError, "private or reserved"):
                    sanitize_url(f"http://{host}/")

    def test_ambiguous_numeric_hosts_rejected(self) -> None:
        for host in ("2130706433", "0x7f000001", "127.1", "0177.0.0.1", "1.2.3.4.5", "example.123"):
            with self.subTest(host=host):
                with self.assertRaisesRegex(UrlSanitizeError, "ambiguous numeric"):
                    sanitize_url(f"http://{host}/")

    def test_allow_private_opt_in(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(url("http://127.0.0.1:8080/", policy), "http://127.0.0.1:8080/")
        self.assertEqual(url("http://localhost/", policy), "http://localhost/")
        self.assertEqual(url("http://[::1]/", policy), "http://[::1]/")


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com", "*.cdn.example"))
        self.assertEqual(policy.allowed_hosts, ("*.cdn.example", "example.com"))
        self.assertTrue(policy.permits("example.com"))
        self.assertTrue(policy.permits("a.b.cdn.example"))
        self.assertFalse(policy.permits("cdn.example"))
        self.assertFalse(policy.permits("www.example.com"))
        self.assertFalse(policy.permits("evilcdn.example"))
        self.assertEqual(url("https://img.cdn.example/x", policy), "https://img.cdn.example/x")

    def test_disallowed_host(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("example.com",))
        for raw in ("https://example.org/", "https://example.com.evil.test/", "https://8.8.8.8/"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
                    sanitize_url(raw, policy)

    def test_empty_allowlist_permits_nothing(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
            sanitize_url("https://example.com/", SanitizePolicy(allowed_hosts=()))

    def test_ip_entries_are_normalized(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("[2001:4860:4860:0::8888]", "8.8.8.8"))
        self.assertEqual(policy.allowed_hosts, ("2001:4860:4860::8888", "8.8.8.8"))
        self.assertEqual(url("http://[2001:4860:4860::8888]/", policy), "http://[2001:4860:4860::8888]/")

    def test_ssrf_check_precedes_allowlist(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaisesRegex(UrlSanitizeError, "private"):
            sanitize_url("http://127.0.0.1/", policy)

    def test_invalid_entries(self) -> None:
        for entries in (("",), (5,), ("bad host",), ("*.[::1]",), ("*.",)):
            with self.subTest(entries=entries):
                with self.assertRaises(UrlSanitizeError):
                    SanitizePolicy(allowed_hosts=entries)  # type: ignore[arg-type]
        with self.assertRaises(UrlSanitizeError):
            SanitizePolicy(allowed_hosts=["example.com"])  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = SanitizePolicy()
        self.assertEqual((policy.allowed_hosts, policy.allow_private), (None, False))
        self.assertEqual(policy.max_length, DEFAULT_MAX_LENGTH)

    def test_invalid_fields(self) -> None:
        for kwargs in ({"max_length": 0}, {"max_length": True}, {"max_length": 1.5}, {"allow_private": 1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(UrlSanitizeError):
                    SanitizePolicy(**kwargs)  # type: ignore[arg-type]

    def test_max_length_boundary(self) -> None:
        raw = "http://example.com/" + "a" * 11
        self.assertEqual(len(raw), 30)
        self.assertEqual(url(raw, SanitizePolicy(max_length=30)), raw)
        with self.assertRaisesRegex(UrlSanitizeError, "exceeds 29"):
            sanitize_url(raw, SanitizePolicy(max_length=29))


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, raw: str, message: str) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, message):
            sanitize_url(raw)

    def test_non_string(self) -> None:
        for value in (None, b"http://example.com/", 42):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    sanitize_url(value)  # type: ignore[arg-type]

    def test_empty(self) -> None:
        self.assert_rejected("", "empty")

    def test_forbidden_characters(self) -> None:
        for raw in (" http://example.com/", "http://example.com/a b", "http://example.com/\n", "http:\\\\example.com"):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "whitespace")

    def test_schemes(self) -> None:
        for raw in ("ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)", "//example.com/", "example.com"):
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "scheme")

    def test_credentials(self) -> None:
        self.assert_rejected("http://user:hunter2@example.com/", "credentials")
        self.assert_rejected("http://@example.com/", "credentials")

    def test_missing_host(self) -> None:
        self.assert_rejected("http:///path", "no host")
        self.assert_rejected("http://:80/", "no host")

    def test_bad_ports(self) -> None:
        self.assert_rejected("http://example.com:0/", "between 1 and 65535")
        self.assert_rejected("http://example.com:65536/", "malformed")
        self.assert_rejected("http://example.com:http/", "malformed")

    def test_bad_hosts(self) -> None:
        long_label = "a" * 64
        long_host = ".".join(["a" * 63] * 4)
        for host in ("-bad.com", "bad-.com", "a..b", "under_score.com", f"{long_label}.com", long_host, "%41.com"):
            with self.subTest(host=host):
                self.assert_rejected(f"http://{host}/", "valid domain")

    def test_bad_ipv6(self) -> None:
        self.assert_rejected("http://[::1/", "malformed")
        self.assert_rejected("http://[not-ip]/", "malformed|valid IPv6")

    def test_errors_do_not_echo_input(self) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url("ftp://secret-token-hunter2.example/")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestBatch(unittest.TestCase):
    def test_empty_batch(self) -> None:
        self.assertEqual(sanitize_urls([]), SanitizeReport((), ()))

    def test_sorted_deduplicated_with_rejections(self) -> None:
        report = sanitize_urls(
            [
                "https://b.example/",
                None,
                "https://A.example/?y=1&x=2",
                "http://127.0.0.1/",
                "https://b.example:443",
                "https://a.example/?x=2&y=1#top",
                "",
            ]
        )
        self.assertEqual(
            [item.url for item in report.accepted],
            ["https://a.example/?x=2&y=1", "https://b.example/"],
        )
        self.assertEqual(
            report.rejected,
            (
                Rejection(1, "url must be a str"),
                Rejection(3, "host resolves to a private or reserved address"),
                Rejection(6, "url is empty"),
            ),
        )

    def test_policy_applied_and_deterministic(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("*.example",))
        values = ("https://z.example/", "https://other.test/", "https://a.example/")
        first = sanitize_urls(values, policy)
        self.assertEqual(sanitize_urls(reversed(values), policy).accepted, first.accepted)
        self.assertEqual([item.host for item in first.accepted], ["a.example", "z.example"])
        self.assertEqual(first.rejected, (Rejection(1, "host is not in the allowlist"),))
        self.assertEqual(sanitize_urls(iter(values), policy), first)


if __name__ == "__main__":
    unittest.main()
