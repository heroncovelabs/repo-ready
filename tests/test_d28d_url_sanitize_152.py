import unittest

from repo_ready.d28d_url_sanitize_152 import (
    RejectedUrl,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


def canonical(raw: str, policy: SanitizePolicy | None = None) -> str:
    return sanitize_url(raw, policy).url


class TestNormalization(unittest.TestCase):
    def test_happy_path_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(scheme="https", host="example.com", port=8443, path="/a/b", query=(("a", "2"), ("z", "1"))),
        )
        self.assertEqual(result.url, "https://example.com:8443/a/b?a=2&z=1")
        self.assertEqual(str(result), result.url)

    def test_default_ports_dropped(self) -> None:
        self.assertEqual(canonical("http://example.com:80/x"), "http://example.com/x")
        self.assertEqual(canonical("https://example.com:443/x"), "https://example.com/x")
        self.assertEqual(canonical("http://example.com:443/x"), "http://example.com:443/x")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)
        for raw in ("http://example.com:0/", "http://example.com:65536/", "http://example.com:abc/"):
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError):
                sanitize_url(raw)

    def test_path_normalization(self) -> None:
        cases = {
            "http://example.com": "http://example.com/",
            "http://example.com/a/./b/../c": "http://example.com/a/c",
            "http://example.com/../../a": "http://example.com/a",
            "http://example.com/a/b/..": "http://example.com/a/",
            "http://example.com/a/.": "http://example.com/a/",
            "http://example.com/%7e%2f": "http://example.com/%7E%2F",
            "http://example.com/café": "http://example.com/caf%C3%A9",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(canonical(raw), expected)

    def test_query_sorted_and_reencoded(self) -> None:
        self.assertEqual(canonical("http://example.com/?b=2&a=2&a=1&c="), "http://example.com/?a=1&a=2&b=2&c=")
        self.assertEqual(canonical("http://example.com/?q=a+b&r=%2F"), "http://example.com/?q=a%20b&r=%2F")
        self.assertEqual(canonical("http://example.com/?"), "http://example.com/")
        self.assertEqual(sanitize_url("http://example.com/?flag").query, (("flag", ""),))

    def test_query_ordering_is_deterministic(self) -> None:
        a = canonical("http://example.com/?x=1&y=2&x=0")
        b = canonical("http://example.com/?y=2&x=0&x=1")
        self.assertEqual(a, b)
        self.assertEqual(a, "http://example.com/?x=0&x=1&y=2")

    def test_host_normalization(self) -> None:
        self.assertEqual(sanitize_url("http://Example.com./").host, "example.com")
        self.assertEqual(sanitize_url("http://bücher.de/").host, "xn--bcher-kva.de")
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        result = sanitize_url("http://[2001:4860:0:0:0:0:0:8888]:8080/")
        self.assertEqual(result.host, "2001:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860::8888]:8080/")

    def test_surrounding_whitespace_stripped(self) -> None:
        self.assertEqual(canonical("  http://example.com/  "), "http://example.com/")


class TestRejections(unittest.TestCase):
    def assertRejected(self, raw: str, fragment: str, policy: SanitizePolicy | None = None) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url(raw, policy)
        self.assertIn(fragment, str(ctx.exception))

    def test_empty_inputs(self) -> None:
        for raw in ("", "   ", "\t\n"):
            with self.subTest(raw=raw):
                self.assertRejected(raw, "empty")

    def test_non_string_input(self) -> None:
        for raw in (None, b"http://example.com/", 3):
            with self.subTest(raw=raw), self.assertRaises(TypeError):
                sanitize_url(raw)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sanitize_url("http://example.com/", {"allow_private": True})  # type: ignore[arg-type]

    def test_schemes(self) -> None:
        for raw in ("ftp://example.com/", "javascript:alert(1)", "example.com/path", "//example.com/", "file:///etc/x"):
            with self.subTest(raw=raw):
                self.assertRejected(raw, "scheme")

    def test_forbidden_characters(self) -> None:
        for raw in ("http://exa mple.com/", "http://example.com/a\nb", "http://example.com\\@evil.com/", "http://e\x00.com/"):
            with self.subTest(raw=raw):
                self.assertRejected(raw, "whitespace")

    def test_credentials(self) -> None:
        self.assertRejected("http://user:hunter2@example.com/", "credentials")
        self.assertRejected("http://@example.com/", "credentials")

    def test_malformed_hosts(self) -> None:
        cases = [
            "http:///path",
            "http://:80/",
            "http://-bad.com/",
            "http://bad-.com/",
            "http://a..b.com/",
            "http://under_score.com/",
            "http://" + "a" * 64 + ".com/",
            "http://" + ".".join(["a" * 60] * 5) + "/",
            "http://[not-ipv6]/",
            "http://example.com../",
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError):
                sanitize_url(raw)

    def test_label_length_boundary(self) -> None:
        host = "a" * 63 + ".com"
        self.assertEqual(sanitize_url(f"http://{host}/").host, host)

    def test_invalid_percent_escapes(self) -> None:
        self.assertRejected("http://example.com/%zz", "percent")
        self.assertRejected("http://example.com/a%2", "percent")
        self.assertRejected("http://example.com/?q=%g1", "percent")

    def test_max_length(self) -> None:
        policy = SanitizePolicy(max_length=25)
        self.assertEqual(canonical("http://example.com/abcdef", policy), "http://example.com/abcdef")
        self.assertRejected("http://example.com/abcdefg", "exceeds 25", policy)


class TestSsrfProtection(unittest.TestCase):
    PRIVATE = [
        "http://127.0.0.1/",
        "http://127.1.2.3:8080/",
        "http://10.0.0.1/",
        "http://172.16.5.4/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://255.255.255.255/",
        "http://[::1]/",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:10.0.0.1]/",
        "http://localhost/",
        "http://LOCALHOST./",
        "http://api.localhost/",
    ]

    AMBIGUOUS = [
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0x7f.1/",
        "http://127.1/",
        "http://017700000001/",
        "http://1.2.3/",
    ]

    def test_private_addresses_rejected(self) -> None:
        for raw in self.PRIVATE:
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError) as ctx:
                sanitize_url(raw)
            self.assertIn("private", str(ctx.exception))

    def test_ambiguous_numeric_hosts_rejected(self) -> None:
        for raw in self.AMBIGUOUS:
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError) as ctx:
                sanitize_url(raw)
            self.assertIn("numeric", str(ctx.exception))

    def test_allow_private_opt_in(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        self.assertEqual(canonical("http://127.0.0.1:8000/", policy), "http://127.0.0.1:8000/")
        self.assertEqual(canonical("http://[::1]/", policy), "http://[::1]/")
        self.assertEqual(canonical("http://localhost/", policy), "http://localhost/")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://2130706433/", policy)

    def test_public_addresses_accepted(self) -> None:
        self.assertEqual(canonical("https://1.1.1.1/"), "https://1.1.1.1/")
        self.assertEqual(canonical("https://[2606:4700:4700::1111]/"), "https://[2606:4700:4700::1111]/")
        self.assertEqual(canonical("https://notlocalhost.com/"), "https://notlocalhost.com/")


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com", "*.cdn.example.org"))
        self.assertEqual(policy.allowed_hosts, ("*.cdn.example.org", "example.com"))
        self.assertEqual(canonical("http://EXAMPLE.com/", policy), "http://example.com/")
        self.assertEqual(canonical("http://a.b.cdn.example.org/", policy), "http://a.b.cdn.example.org/")
        for raw in (
            "http://www.example.com/",
            "http://cdn.example.org/",
            "http://evilcdn.example.org/",
            "http://example.com.evil.net/",
        ):
            with self.subTest(raw=raw), self.assertRaises(UrlSanitizeError) as ctx:
                sanitize_url(raw, policy)
            self.assertIn("allowlist", str(ctx.exception))

    def test_entries_are_normalized_and_deduplicated(self) -> None:
        policy = SanitizePolicy(allowed_hosts=["bücher.de", "XN--BCHER-KVA.DE", " example.com. "])
        self.assertEqual(policy.allowed_hosts, ("example.com", "xn--bcher-kva.de"))
        self.assertEqual(canonical("http://bücher.de/", policy), "http://xn--bcher-kva.de/")

    def test_allowlisted_private_host_still_rejected(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.0.0.1/", policy)
        allowed = SanitizePolicy(allowed_hosts=("127.0.0.1",), allow_private=True)
        self.assertEqual(canonical("http://127.0.0.1/", allowed), "http://127.0.0.1/")

    def test_scheme_restriction(self) -> None:
        policy = SanitizePolicy(allowed_schemes=("HTTPS",))
        self.assertEqual(policy.allowed_schemes, ("https",))
        self.assertEqual(canonical("https://example.com/", policy), "https://example.com/")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com/", policy)


class TestPolicyValidation(unittest.TestCase):
    def test_rejects_bad_policies(self) -> None:
        bad = [
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": None},
            {"allowed_hosts": ("",)},
            {"allowed_hosts": (3,)},
            {"allowed_hosts": ("bad host",)},
            {"allowed_hosts": ("*.",)},
            {"allowed_hosts": ("a.*.com",)},
            {"allowed_schemes": ()},
            {"allowed_schemes": ("ftp",)},
            {"allowed_schemes": "https"},
            {"allow_private": 1},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": 1.5},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)

    def test_policy_is_immutable(self) -> None:
        policy = SanitizePolicy()
        with self.assertRaises(AttributeError):
            policy.allow_private = True  # type: ignore[misc]


class TestSanitizeUrls(unittest.TestCase):
    def test_batch_sorted_deduplicated_with_rejections(self) -> None:
        report = sanitize_urls(
            [
                "https://b.example.com/?y=1&x=2",
                None,
                "HTTPS://B.example.com:443/?x=2&y=1",
                "http://127.0.0.1/",
                "https://a.example.com/",
                "",
            ]
        )
        self.assertEqual(
            [item.url for item in report.accepted],
            ["https://a.example.com/", "https://b.example.com/?x=2&y=1"],
        )
        self.assertEqual([item.index for item in report.rejected], [1, 3, 5])
        self.assertEqual(report.rejected[0], RejectedUrl(1, None, "url must be a string"))
        self.assertIn("private", report.rejected[1].reason)
        self.assertEqual(report.rejected[2].value, "")

    def test_empty_batch(self) -> None:
        report = sanitize_urls([])
        self.assertEqual((report.accepted, report.rejected), ((), ()))

    def test_order_independent(self) -> None:
        urls = ["http://c.com/", "http://a.com/", "http://b.com/"]
        self.assertEqual(sanitize_urls(urls), sanitize_urls(reversed(urls)))

    def test_policy_applied(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("a.com",))
        report = sanitize_urls(("http://a.com/", "http://b.com/"), policy)
        self.assertEqual([item.host for item in report.accepted], ["a.com"])
        self.assertEqual([item.index for item in report.rejected], [1])

    def test_rejects_single_string(self) -> None:
        for raws in ("http://a.com/", b"http://a.com/"):
            with self.subTest(raws=raws), self.assertRaises(TypeError):
                sanitize_urls(raws)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
