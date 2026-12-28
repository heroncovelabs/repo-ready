import unittest

from repo_ready.d28d_url_sanitize_112 import (
    DEFAULT_MAX_LENGTH,
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    is_private_host,
    sanitize_many,
    sanitize_url,
)


def clean(url: str, **policy) -> str:
    return sanitize_url(url, SanitizePolicy(**policy)).url


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_returns_structured_result(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(
                scheme="https",
                host="example.com",
                port=8443,
                path="/a/b",
                query=(("a", "2"), ("z", "1")),
            ),
        )
        self.assertEqual(str(result), "https://example.com:8443/a/b?a=2&z=1")

    def test_drops_default_ports_and_adds_root_path(self) -> None:
        self.assertEqual(clean("http://example.com:80"), "http://example.com/")
        self.assertEqual(clean("https://example.com:443/x"), "https://example.com/x")
        self.assertEqual(clean("http://example.com:443/"), "http://example.com:443/")

    def test_surrounding_whitespace_and_trailing_dot(self) -> None:
        self.assertEqual(clean("  https://example.com./  "), "https://example.com/")

    def test_resolves_dot_segments(self) -> None:
        cases = {
            "http://e.com/a/b/../c": "http://e.com/a/c",
            "http://e.com/a/./b/": "http://e.com/a/b/",
            "http://e.com/a/..": "http://e.com/",
            "http://e.com/../../x": "http://e.com/x",
            "http://e.com/a/.": "http://e.com/a/",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(clean(url), expected)

    def test_percent_encoding_is_canonical(self) -> None:
        self.assertEqual(clean("http://e.com/a%2fb/café"), "http://e.com/a%2Fb/caf%C3%A9")

    def test_query_is_sorted_and_reencoded(self) -> None:
        self.assertEqual(
            clean("http://e.com/?b=2&a=x+y&a=1&empty=&flag"),
            "http://e.com/?a=1&a=x%20y&b=2&empty=&flag=",
        )
        self.assertEqual(clean("http://e.com/?q=a%26b"), "http://e.com/?q=a%26b")

    def test_query_order_kept_when_sorting_disabled(self) -> None:
        self.assertEqual(clean("http://e.com/?b=2&a=1", sort_query=False), "http://e.com/?b=2&a=1")

    def test_empty_query_and_fragment_are_dropped(self) -> None:
        self.assertEqual(clean("http://e.com/x?#"), "http://e.com/x")

    def test_fragment_kept_when_requested(self) -> None:
        self.assertEqual(clean("http://e.com/#Top", keep_fragment=True), "http://e.com/#Top")

    def test_idna_hosts(self) -> None:
        self.assertEqual(clean("http://Bücher.example/"), "http://xn--bcher-kva.example/")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(clean("http://8.8.8.8/"), "http://8.8.8.8/")
        self.assertEqual(
            clean("http://[2001:4860:4860:0:0:0:0:8888]:8080/"),
            "http://[2001:4860:4860::8888]:8080/",
        )

    def test_is_deterministic(self) -> None:
        url = "https://e.com/p?c=3&b=2&a=1"
        self.assertEqual(clean(url), clean(url))


class TestSsrfProtection(unittest.TestCase):
    def test_rejects_private_and_local_hosts(self) -> None:
        hosts = [
            "localhost",
            "api.localhost",
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "[::1]",
            "[fe80::1]",
            "[fc00::1]",
            "[::ffff:127.0.0.1]",
            "[::]",
        ]
        for host in hosts:
            with self.subTest(host=host), self.assertRaisesRegex(UrlSanitizeError, "private or local"):
                sanitize_url(f"http://{host}/")

    def test_rejects_ambiguous_numeric_hosts(self) -> None:
        for host in ("2130706433", "0x7f000001", "127.1", "0177.0.0.1", "0x7f.1"):
            with self.subTest(host=host), self.assertRaisesRegex(UrlSanitizeError, "ambiguous numeric"):
                sanitize_url(f"http://{host}/")

    def test_allow_private_opt_in(self) -> None:
        self.assertEqual(clean("http://127.0.0.1:8000/", allow_private=True), "http://127.0.0.1:8000/")
        self.assertEqual(clean("http://localhost/", allow_private=True), "http://localhost/")

    def test_rejects_zone_ids(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://[fe80::1%25eth0]/", SanitizePolicy(allow_private=True))

    def test_is_private_host(self) -> None:
        self.assertTrue(is_private_host("localhost"))
        self.assertTrue(is_private_host("10.0.0.1"))
        self.assertFalse(is_private_host("8.8.8.8"))
        self.assertFalse(is_private_host("example.com"))


class TestHostAllowlist(unittest.TestCase):
    def test_exact_and_wildcard_entries(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com", "*.cdn.example.org"))
        self.assertEqual(sanitize_url("http://example.com/", policy).host, "example.com")
        self.assertEqual(sanitize_url("http://a.b.cdn.example.org/", policy).host, "a.b.cdn.example.org")
        for url in ("http://cdn.example.org/", "http://www.example.com/", "http://evilexample.com/"):
            with self.subTest(url=url), self.assertRaisesRegex(UrlSanitizeError, "allowlist"):
                sanitize_url(url, policy)

    def test_suffix_trick_is_rejected(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("*.example.com",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://evilexample.com/", policy)

    def test_allowlist_is_normalized(self) -> None:
        policy = SanitizePolicy(allowed_hosts=["b.com", "A.com", "a.com", "*.C.com"])
        self.assertEqual(policy.allowed_hosts, ("*.c.com", "a.com", "b.com"))

    def test_allowlist_does_not_bypass_private_check(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaisesRegex(UrlSanitizeError, "private"):
            sanitize_url("http://127.0.0.1/", policy)

    def test_empty_allowlist_accepts_any_public_host(self) -> None:
        self.assertEqual(clean("http://anything.example/"), "http://anything.example/")


class TestInvalidInput(unittest.TestCase):
    def test_rejects_malformed_urls(self) -> None:
        bad = [
            "",
            "   ",
            "example.com",
            "ftp://example.com/",
            "javascript:alert(1)",
            "http://",
            "http:///path",
            "http://user:hunter2@example.com/",
            "http://@example.com/",
            "http://exa mple.com/",
            "http://example.com/a\tb",
            "http://example.com\\@evil.com/",
            "http://example.com:99999/",
            "http://example.com:0/",
            "http://example.com:abc/",
            "http://[::1/",
            "http://-bad-.com/",
            "http://under_score.com/",
            "http://" + "a" * 64 + ".com/",
            "http://e.com/%zz",
            "http://e.com/%2",
        ]
        for url in bad:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url)

    def test_length_boundary(self) -> None:
        base = "http://e.com/"
        exact = base + "a" * (DEFAULT_MAX_LENGTH - len(base))
        self.assertEqual(clean(exact), exact)
        with self.assertRaisesRegex(UrlSanitizeError, "exceeds"):
            sanitize_url(exact + "a")
        self.assertEqual(clean("http://e.com/", max_length=13), "http://e.com/")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://e.com/", SanitizePolicy(max_length=12))

    def test_host_length_boundary(self) -> None:
        host = ".".join(["a" * 63] * 3 + ["b" * 61])
        self.assertEqual(len(host), 253)
        self.assertEqual(sanitize_url(f"http://{host}/").host, host)
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(f"http://{host}b/")

    def test_rejects_non_string_inputs(self) -> None:
        for value in (None, 1, b"http://e.com/"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                sanitize_url(value)
        with self.assertRaises(TypeError):
            sanitize_url("http://e.com/", {"allow_private": True})

    def test_rejects_bad_policies(self) -> None:
        cases = [
            {"allowed_hosts": "example.com"},
            {"allowed_hosts": [3]},
            {"allowed_hosts": [""]},
            {"allowed_hosts": ["bad host"]},
            {"allowed_schemes": ()},
            {"allowed_schemes": ("ftp",)},
            {"allowed_schemes": "http"},
            {"allow_private": 1},
            {"sort_query": None},
            {"keep_fragment": "yes"},
            {"max_length": 0},
            {"max_length": True},
            {"max_length": 10.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)

    def test_scheme_restriction(self) -> None:
        policy = SanitizePolicy(allowed_schemes=("HTTPS",))
        self.assertEqual(policy.allowed_schemes, ("https",))
        with self.assertRaisesRegex(UrlSanitizeError, "scheme"):
            sanitize_url("http://e.com/", policy)


class TestSanitizeMany(unittest.TestCase):
    def test_sorted_unique_accepted_and_ordered_rejections(self) -> None:
        report = sanitize_many(
            [
                "https://b.com/?y=2&x=1",
                "http://127.0.0.1/",
                "HTTPS://B.com/?x=1&y=2",
                None,
                "https://a.com",
            ]
        )
        self.assertEqual(report.accepted, ("https://a.com/", "https://b.com/?x=1&y=2"))
        self.assertEqual([r.index for r in report.rejected], [1, 3])
        self.assertEqual(report.rejected[1], Rejection(index=3, value="None", reason="url must be a string"))
        self.assertIn("private", report.rejected[0].reason)

    def test_empty_input(self) -> None:
        report = sanitize_many([])
        self.assertEqual((report.accepted, report.rejected), ((), ()))

    def test_uses_policy(self) -> None:
        report = sanitize_many(["http://a.com/", "http://b.com/"], SanitizePolicy(allowed_hosts=("a.com",)))
        self.assertEqual(report.accepted, ("http://a.com/",))
        self.assertEqual(report.rejected[0].value, "http://b.com/")

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_many("http://a.com/")


if __name__ == "__main__":
    unittest.main()
