import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_122 import (
    SanitizedUrl,
    UrlPolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


def canonical(url: str, policy: UrlPolicy | None = None) -> str:
    return sanitize_url(url, policy).url


class TestNormalization(unittest.TestCase):
    def test_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?y=2&x=1#frag")
        self.assertEqual(
            result,
            SanitizedUrl("https", "example.com", 8443, "/a/b", (("x", "1"), ("y", "2"))),
        )
        self.assertEqual(str(result), "https://example.com:8443/a/b?x=1&y=2")

    def test_default_ports_dropped(self) -> None:
        self.assertEqual(canonical("http://example.com:80/"), "http://example.com/")
        self.assertEqual(canonical("https://example.com:443/"), "https://example.com/")
        self.assertEqual(canonical("http://example.com:443/"), "http://example.com:443/")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)
        self.assertIsNone(sanitize_url("http://example.com:/").port)

    def test_empty_path_becomes_root(self) -> None:
        self.assertEqual(canonical("http://example.com"), "http://example.com/")
        self.assertEqual(canonical("http://example.com?b=1"), "http://example.com/?b=1")

    def test_dot_segments_resolved(self) -> None:
        self.assertEqual(canonical("http://example.com/a/./b/../c"), "http://example.com/a/c")
        self.assertEqual(canonical("http://example.com/../../x"), "http://example.com/x")
        self.assertEqual(canonical("http://example.com/a/b/.."), "http://example.com/a/")
        self.assertEqual(canonical("http://example.com/a//b/"), "http://example.com/a//b/")

    def test_path_escaping(self) -> None:
        self.assertEqual(canonical("http://example.com/%7e%2f"), "http://example.com/%7E%2F")
        self.assertEqual(canonical("http://example.com/café"), "http://example.com/caf%C3%A9")

    def test_query_sorted_by_name_then_value(self) -> None:
        result = sanitize_url("http://example.com/?b=2&a=9&b=1&c=&a=1")
        self.assertEqual(result.query, (("a", "1"), ("a", "9"), ("b", "1"), ("b", "2"), ("c", "")))
        self.assertEqual(result.url, "http://example.com/?a=1&a=9&b=1&b=2&c=")

    def test_query_reencoded(self) -> None:
        self.assertEqual(
            canonical("http://example.com/?q=a+b&r=%2f&s=x%26y"),
            "http://example.com/?q=a%20b&r=%2F&s=x%26y",
        )

    def test_empty_query_and_fragment_dropped(self) -> None:
        self.assertEqual(canonical("http://example.com/p?#"), "http://example.com/p")

    def test_trailing_dot_and_idna_host(self) -> None:
        self.assertEqual(sanitize_url("http://example.com./").host, "example.com")
        self.assertEqual(sanitize_url("http://bücher.example/").host, "xn--bcher-kva.example")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(canonical("http://8.8.8.8/"), "http://8.8.8.8/")
        result = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860:4860::8888]:8080/")

    def test_idempotent(self) -> None:
        once = canonical("HTTP://Example.com:80/a/../b?z=1&a=2#x")
        self.assertEqual(canonical(once), once)

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("http://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.host = "evil.example"  # type: ignore[misc]


class TestSsrfProtection(unittest.TestCase):
    BLOCKED = (
        "http://127.0.0.1/",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/",
        "http://100.64.0.1/",
        "http://224.0.0.1/",
        "http://[::1]/",
        "http://[::]/",
        "http://[fc00::1]/",
        "http://[fe80::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[ff02::1]/",
        "http://localhost/",
        "http://LOCALHOST./",
        "http://api.localhost/",
    )

    def test_private_targets_rejected(self) -> None:
        for url in self.BLOCKED:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_private_targets_allowed_by_policy(self) -> None:
        policy = UrlPolicy(allow_private=True)
        self.assertEqual(canonical("http://127.0.0.1:8080/", policy), "http://127.0.0.1:8080/")
        self.assertEqual(canonical("http://[::1]/", policy), "http://[::1]/")
        self.assertEqual(canonical("http://localhost/", policy), "http://localhost/")

    def test_numeric_shorthands_always_rejected(self) -> None:
        for host in ("2130706433", "0x7f000001", "127.1", "0x7f.1", "017700000001"):
            for allow_private in (False, True):
                with self.subTest(host=host, allow_private=allow_private):
                    with self.assertRaisesRegex(UrlSanitizeError, "ambiguous numeric"):
                        sanitize_url(f"http://{host}/", UrlPolicy(allow_private=allow_private))

    def test_zone_identifier_rejected(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, "zone"):
            sanitize_url("http://[fe80::1%25eth0]/", UrlPolicy(allow_private=True))

    def test_credentials_rejected(self) -> None:
        for url in ("http://user:hunter2@example.com/", "http://user@example.com/", "http://@example.com/"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(UrlSanitizeError, "credentials"):
                    sanitize_url(url)

    def test_backslash_confusion_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://evil.example\\@good.example/")


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = UrlPolicy(allowed_hosts=frozenset({"Example.com", "*.cdn.example.net"}))

    def test_patterns_normalized(self) -> None:
        self.assertEqual(self.policy.allowed_hosts, frozenset({"example.com", "*.cdn.example.net"}))

    def test_exact_match(self) -> None:
        self.assertEqual(canonical("http://EXAMPLE.com/", self.policy), "http://example.com/")
        with self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
            sanitize_url("http://www.example.com/", self.policy)

    def test_wildcard_matches_subdomains_only(self) -> None:
        self.assertEqual(sanitize_url("https://a.cdn.example.net/", self.policy).host, "a.cdn.example.net")
        self.assertEqual(sanitize_url("https://x.y.cdn.example.net/", self.policy).host, "x.y.cdn.example.net")
        for host in ("cdn.example.net", "evilcdn.example.net", "a.cdn.example.net.evil.org"):
            with self.subTest(host=host), self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
                sanitize_url(f"https://{host}/", self.policy)

    def test_allowlist_does_not_bypass_ssrf(self) -> None:
        policy = UrlPolicy(allowed_hosts=frozenset({"127.0.0.1"}))
        with self.assertRaisesRegex(UrlSanitizeError, "publicly routable"):
            sanitize_url("http://127.0.0.1/", policy)
        allowed = UrlPolicy(allowed_hosts=frozenset({"127.0.0.1"}), allow_private=True)
        self.assertEqual(canonical("http://127.0.0.1/", allowed), "http://127.0.0.1/")

    def test_empty_allowlist_permits_public_hosts(self) -> None:
        self.assertTrue(UrlPolicy().permits_host("anything.example"))

    def test_accepts_other_collections(self) -> None:
        policy = UrlPolicy(allowed_hosts=["a.example", "a.example"])  # type: ignore[arg-type]
        self.assertEqual(policy.allowed_hosts, frozenset({"a.example"}))


class TestPolicyValidation(unittest.TestCase):
    def test_invalid_policy_types(self) -> None:
        cases = (
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": None},
            {"allowed_hosts": frozenset({1})},
            {"allow_private": 1},
            {"max_length": "10"},
            {"max_length": True},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                UrlPolicy(**kwargs)  # type: ignore[arg-type]

    def test_invalid_policy_values(self) -> None:
        with self.assertRaises(ValueError):
            UrlPolicy(max_length=0)
        for entry in ("", "*.", "bad host", "-a.example", "*.*.example"):
            with self.subTest(entry=entry), self.assertRaises(UrlSanitizeError):
                UrlPolicy(allowed_hosts=frozenset({entry}))

    def test_max_length_boundary(self) -> None:
        url = "http://example.com/"
        self.assertEqual(canonical(url, UrlPolicy(max_length=len(url))), url)
        with self.assertRaisesRegex(UrlSanitizeError, "exceeds"):
            sanitize_url(url, UrlPolicy(max_length=len(url) - 1))


class TestInvalidUrls(unittest.TestCase):
    def test_non_string(self) -> None:
        for value in (None, b"http://example.com/", 42):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)  # type: ignore[arg-type]

    def test_malformed(self) -> None:
        cases = (
            "",
            " http://example.com/",
            "http://exa mple.com/",
            "http://example.com/\n",
            "http://example.com/\x00",
            "ftp://example.com/",
            "javascript:alert(1)",
            "example.com/path",
            "//example.com/",
            "http:///path",
            "http://",
            "http://[::1/",
            "http://example.com:0/",
            "http://example.com:65536/",
            "http://example.com:port/",
            "http://example.com/%zz",
            "http://example.com/%4",
            "http://exa_mple.com/",
            "http://-example.com/",
            "http://example..com/",
            "http://%65xample.com/",
            "http://" + "a" * 64 + ".example/",
            "http://" + ".".join(["a" * 63] * 4) + "/",
        )
        for url in cases:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_url("gopher://example.com/")

    def test_label_length_boundary(self) -> None:
        host = "a" * 63 + ".example"
        self.assertEqual(sanitize_url(f"http://{host}/").host, host)


class TestBatch(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(sanitize_urls([]), ())

    def test_sorted_and_deduplicated(self) -> None:
        results = sanitize_urls(
            [
                "https://b.example/",
                "http://A.example:80/?y=1&x=2",
                "https://b.example:443/#top",
                "http://a.example/?x=2&y=1",
            ]
        )
        self.assertEqual(
            [r.url for r in results],
            ["http://a.example/?x=2&y=1", "https://b.example/"],
        )

    def test_deterministic_across_input_order(self) -> None:
        urls = ["https://c.example/", "https://a.example/", "https://b.example/"]
        self.assertEqual(sanitize_urls(urls), sanitize_urls(reversed(urls)))

    def test_policy_applied(self) -> None:
        policy = UrlPolicy(allowed_hosts=frozenset({"a.example"}))
        with self.assertRaisesRegex(UrlSanitizeError, r"^urls\[1\]: host 'b.example'"):
            sanitize_urls(["http://a.example/", "http://b.example/"], policy)

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, r"^urls\[2\]: url is empty$"):
            sanitize_urls(["http://a.example/", "http://b.example/", ""])
        with self.assertRaisesRegex(TypeError, r"^urls\[0\]: url must be a string$"):
            sanitize_urls([None])  # type: ignore[list-item]

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_urls("http://a.example/")


if __name__ == "__main__":
    unittest.main()
