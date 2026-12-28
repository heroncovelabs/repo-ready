import unittest

from repo_ready.d28d_url_sanitize_012 import (
    SanitizedUrl,
    SanitizePolicy,
    SanitizeReport,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


def canonical(url: str, policy: SanitizePolicy | None = None) -> str:
    return sanitize_url(url, policy).url


class TestNormalization(unittest.TestCase):
    def test_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(scheme="https", host="example.com", port=8443, path="/a/b", query=(("a", "2"), ("z", "1"))),
        )
        self.assertEqual(result.url, "https://example.com:8443/a/b?a=2&z=1")

    def test_canonical_forms(self) -> None:
        cases = {
            "http://example.com": "http://example.com/",
            "http://example.com:80/x": "http://example.com/x",
            "https://example.com:443/x": "https://example.com/x",
            "http://example.com:443/x": "http://example.com:443/x",
            "http://example.com./": "http://example.com/",
            "http://example.com/a/./b/../c": "http://example.com/a/c",
            "http://example.com/a/b/..": "http://example.com/a/",
            "http://example.com/../../x": "http://example.com/x",
            "http://example.com/a/": "http://example.com/a/",
            "http://example.com/%7e%2f": "http://example.com/%7E%2F",
            "http://example.com/café": "http://example.com/caf%C3%A9",
            "http://example.com/<x>": "http://example.com/%3Cx%3E",
            "http://example.com/?": "http://example.com/",
            "http://example.com/#only-fragment": "http://example.com/",
            "http://bücher.de/": "http://xn--bcher-kva.de/",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(canonical(raw), expected)

    def test_query_sorting_and_encoding(self) -> None:
        self.assertEqual(
            canonical("http://example.com/?b=2&a=2&a=1&c&d=x+y&e=%2F&&"),
            "http://example.com/?a=1&a=2&b=2&c=&d=x%20y&e=%2F",
        )

    def test_idempotent_and_deterministic(self) -> None:
        raw = "HTTP://Example.com:80/a/../b?y=2&x=1"
        once = canonical(raw)
        self.assertEqual(canonical(once), once)
        self.assertEqual(canonical(raw), once)

    def test_public_ip_literals(self) -> None:
        self.assertEqual(canonical("http://8.8.8.8/"), "http://8.8.8.8/")
        self.assertEqual(canonical("http://[2001:4860:4860:0:0:0:0:8888]:8080/"), "http://[2001:4860:4860::8888]:8080/")


class TestPrivateAddresses(unittest.TestCase):
    PRIVATE = [
        "http://127.0.0.1/",
        "http://127.0.0.1./",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://localhost/",
        "http://LOCALHOST:8080/",
        "http://api.localhost/",
    ]

    def test_rejected_by_default(self) -> None:
        for url in self.PRIVATE:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_allowed_when_opted_in(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(canonical("http://127.0.0.1:8000/", policy), "http://127.0.0.1:8000/")
        self.assertEqual(canonical("http://[::1]/", policy), "http://[::1]/")
        self.assertEqual(canonical("http://localhost/", policy), "http://localhost/")

    def test_ambiguous_numeric_hosts_always_rejected(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        for url in ("http://2130706433/", "http://0x7f.0.0.1/", "http://127.1/", "http://0177.0.0.1/", "http://a.0x10/"):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"Example.com", "*.CDN.example.org"}))
        self.assertEqual(policy.allowed_hosts, frozenset({"example.com", "*.cdn.example.org"}))
        self.assertEqual(canonical("http://EXAMPLE.com/", policy), "http://example.com/")
        self.assertEqual(canonical("https://a.b.cdn.example.org/", policy), "https://a.b.cdn.example.org/")
        for url in (
            "http://www.example.com/",
            "http://cdn.example.org/",
            "http://evilcdn.example.org/",
            "http://example.com.evil.net/",
        ):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_idn_allowlist_entries_are_encoded(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"bücher.de"}))
        self.assertTrue(policy.host_allowed("xn--bcher-kva.de"))

    def test_allowlist_does_not_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"127.0.0.1"}))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.0.0.1/", policy)

    def test_empty_allowlist_allows_any_public_host(self) -> None:
        self.assertTrue(SanitizePolicy().host_allowed("anything.example"))


class TestInvalidUrls(unittest.TestCase):
    def test_rejected(self) -> None:
        bad = [
            "",
            "ftp://example.com/",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "example.com/path",
            "//example.com/",
            "http://",
            "http:///path",
            "http://:80/",
            "http://user:hunter2@example.com/",
            "http://@example.com/",
            " http://example.com/",
            "http://example.com/a b",
            "http://exa\tmple.com/",
            "http://example.com/\n",
            "http://example.com\\@evil.com/",
            "http://example.com:0/",
            "http://example.com:65536/",
            "http://example.com:abc/",
            "http://exa_mple.com/",
            "http://-example.com/",
            "http://a..b/",
            "http://" + "a" * 64 + ".com/",
            "http://" + ".".join(["a" * 63] * 4) + "/",
            "http://[::1/",
            "http://example.com/%zz",
            "http://example.com/?a=%G1",
            "http://example.com/?a=%FF",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_non_string_inputs(self) -> None:
        for value in (None, 42, b"http://example.com/", ["http://example.com/"]):
            with self.subTest(value=value), self.assertRaises(UrlSanitizeError):
                sanitize_url(value)  # type: ignore[arg-type]

    def test_length_boundary(self) -> None:
        prefix = "http://example.com/"
        policy = SanitizePolicy(max_length=30)
        self.assertEqual(canonical(prefix + "a" * (30 - len(prefix)), policy), prefix + "a" * 11)
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(prefix + "a" * (31 - len(prefix)), policy)

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)

    def test_bad_policy_argument(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com/", {"allow_private": True})  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        bad = [
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": 5},
            {"allowed_hosts": frozenset({""})},
            {"allowed_hosts": frozenset({"bad host"})},
            {"allowed_hosts": [3]},
            {"allowed_hosts": ["*."]},
            {"allow_private": 1},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": "10"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)  # type: ignore[arg-type]

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(SanitizePolicy(allowed_hosts=["a.com", "A.com"]).allowed_hosts, frozenset({"a.com"}))  # type: ignore[arg-type]


class TestSanitizeUrls(unittest.TestCase):
    def test_batch_is_sorted_deduplicated_and_reports_rejects(self) -> None:
        report = sanitize_urls(
            [
                "https://b.example.com/?y=1&x=2",
                "http://a.example.com",
                "ftp://a.example.com/",
                "HTTP://A.example.com:80/",
                None,  # type: ignore[list-item]
                "http://10.0.0.1/",
            ]
        )
        self.assertEqual(report.accepted, ("http://a.example.com/", "https://b.example.com/?x=2&y=1"))
        self.assertEqual([index for index, _ in report.rejected], [2, 4, 5])
        self.assertTrue(all(reason for _, reason in report.rejected))

    def test_empty_input(self) -> None:
        self.assertEqual(sanitize_urls([]), SanitizeReport(accepted=(), rejected=()))

    def test_accepts_generators_and_policy(self) -> None:
        policy = SanitizePolicy(allowed_hosts=frozenset({"a.com"}))
        report = sanitize_urls((url for url in ("http://a.com/", "http://b.com/")), policy)
        self.assertEqual(report.accepted, ("http://a.com/",))
        self.assertEqual(report.rejected[0][0], 1)

    def test_rejects_non_iterable(self) -> None:
        for value in ("http://a.com/", 3, None):
            with self.subTest(value=value), self.assertRaises(UrlSanitizeError):
                sanitize_urls(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
