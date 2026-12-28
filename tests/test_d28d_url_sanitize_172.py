import ipaddress
import unittest

from repo_ready.d28d_url_sanitize_172 import (
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    is_public_ip,
    sanitize_url,
    sanitize_urls,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_returns_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?y=2&x=1")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com:8443/a/b?x=1&y=2",
                scheme="https",
                host="example.com",
                port=8443,
                path="/a/b",
                query=(("x", "1"), ("y", "2")),
                fragment="",
            ),
        )

    def test_normalizes_equivalent_urls(self) -> None:
        cases = {
            "http://example.com": "http://example.com/",
            "http://example.com:80/": "http://example.com/",
            "https://example.com:443/x": "https://example.com/x",
            "http://example.com:443/": "http://example.com:443/",
            "http://example.com./": "http://example.com/",
            "http://example.com/a/./b/../c": "http://example.com/a/c",
            "http://example.com/a/..": "http://example.com/",
            "http://example.com/a/.": "http://example.com/a/",
            "http://example.com/../../x": "http://example.com/x",
            "http://example.com/a%2fb%7E": "http://example.com/a%2Fb%7E",
            "http://example.com/café": "http://example.com/caf%C3%A9",
            "http://example.com/?": "http://example.com/",
            "http://example.com/#top": "http://example.com/",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(sanitize_url(raw).url, expected)

    def test_query_sorted_and_reencoded(self) -> None:
        result = sanitize_url("http://example.com/?b=2&a=z&a=y&empty=&flag&sp=a+b&&")
        self.assertEqual(
            result.query,
            (("a", "y"), ("a", "z"), ("b", "2"), ("empty", ""), ("flag", ""), ("sp", "a b")),
        )
        self.assertEqual(result.url, "http://example.com/?a=y&a=z&b=2&empty=&flag=&sp=a%20b")

    def test_query_order_preserved_when_not_sorting(self) -> None:
        result = sanitize_url("http://example.com/?b=2&a=1", SanitizePolicy(sort_query=False))
        self.assertEqual(result.url, "http://example.com/?b=2&a=1")

    def test_keep_fragment(self) -> None:
        result = sanitize_url("http://example.com/p#sec%2a?x", SanitizePolicy(keep_fragment=True))
        self.assertEqual(result.fragment, "sec%2A?x")
        self.assertEqual(result.url, "http://example.com/p#sec%2A?x")

    def test_idna_host(self) -> None:
        result = sanitize_url("https://Bücher.example/")
        self.assertEqual(result.host, "xn--bcher-kva.example")
        self.assertEqual(result.url, "https://xn--bcher-kva.example/")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")
        ipv6 = sanitize_url("http://[2001:4860:4860:0:0:0:0:8888]:8080/")
        self.assertEqual(ipv6.host, "2001:4860:4860::8888")
        self.assertEqual(ipv6.url, "http://[2001:4860:4860::8888]:8080/")

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)
        self.assertIsNone(sanitize_url("http://example.com:/").port)

    def test_max_length_boundary(self) -> None:
        url = "http://example.com/" + "a" * 11
        self.assertEqual(len(url), 30)
        self.assertEqual(sanitize_url(url, SanitizePolicy(max_length=30)).url, url)
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(url + "a", SanitizePolicy(max_length=30))

    def test_is_deterministic(self) -> None:
        url = "http://example.com/x?z=1&a=2"
        self.assertEqual(sanitize_url(url), sanitize_url(url))


class TestSanitizeUrlRejections(unittest.TestCase):
    def assert_rejected(self, urls, policy=None) -> None:
        for url in urls:
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_non_string_and_empty(self) -> None:
        self.assert_rejected([None, b"http://example.com/", 42, ""])

    def test_bad_schemes(self) -> None:
        self.assert_rejected(
            [
                "ftp://example.com/",
                "file:///etc/passwd",
                "javascript:alert(1)",
                "example.com/path",
                "//example.com/",
                "mailto:a@example.com",
            ]
        )

    def test_scheme_restriction(self) -> None:
        self.assert_rejected(["http://example.com/"], SanitizePolicy(allowed_schemes=("https",)))

    def test_malformed_structure(self) -> None:
        self.assert_rejected(
            [
                "http://",
                "http:///path",
                "http://example.com:99999/",
                "http://example.com:0/",
                "http://example.com:-1/",
                "http://example.com:http/",
                "http://[::1/",
                "http://[not-ipv6]/",
                "http://[fe80::1%25eth0]/",
                "http://exa mple.com/",
                " http://example.com/",
                "http://example.com/\n",
                "http://example.com/\x00",
                "http://evil.com\\@good.com/",
                "http://example.com/%zz",
                "http://example.com/%4",
                "http://example.com/?q=%ff",
                "http://-bad.example/",
                "http://bad_.example/",
                "http://" + "a" * 64 + ".example/",
                "http://" + ".".join(["a" * 63] * 4) + "/",
                "http://./",
            ]
        )

    def test_credentials_rejected(self) -> None:
        self.assert_rejected(["http://user:hunter2@example.com/", "http://user@example.com/", "http://@example.com/"])

    def test_private_addresses_rejected(self) -> None:
        self.assert_rejected(
            [
                "http://127.0.0.1/",
                "http://10.1.2.3/",
                "http://172.16.0.1/",
                "http://192.168.1.1/",
                "http://169.254.169.254/latest/meta-data/",
                "http://0.0.0.0/",
                "http://100.64.0.1/",
                "http://224.0.0.1/",
                "http://255.255.255.255/",
                "http://[::1]/",
                "http://[::]/",
                "http://[fe80::1]/",
                "http://[fc00::1]/",
                "http://[ff02::1]/",
                "http://[::ffff:127.0.0.1]/",
                "http://[2002:7f00:1::]/",
                "http://localhost/",
                "http://LOCALHOST./",
                "http://api.localhost/",
            ]
        )

    def test_ambiguous_numeric_hosts_rejected(self) -> None:
        self.assert_rejected(
            [
                "http://2130706433/",
                "http://0x7f000001/",
                "http://0x7f.1/",
                "http://127.1/",
                "http://017.0.0.1/",
                "http://1.2.3.4.5/",
            ]
        )

    def test_private_allowed_when_disabled(self) -> None:
        policy = SanitizePolicy(reject_private=False)
        self.assertEqual(sanitize_url("http://127.0.0.1:8080/", policy).url, "http://127.0.0.1:8080/")
        self.assertEqual(sanitize_url("http://localhost/", policy).host, "localhost")
        self.assertEqual(sanitize_url("http://[::1]/", policy).url, "http://[::1]/")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://2130706433/", policy)

    def test_rejects_bad_policy_argument(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com/", {"reject_private": False})


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard_matching(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com.", "*.cdn.example.org", "8.8.8.8"))
        self.assertEqual(policy.allowed_hosts, ("*.cdn.example.org", "8.8.8.8", "example.com"))
        for url in ("http://example.com/", "http://a.cdn.example.org/", "http://x.y.cdn.example.org/", "http://8.8.8.8/"):
            with self.subTest(url=url):
                sanitize_url(url, policy)
        for url in (
            "http://www.example.com/",
            "http://cdn.example.org/",
            "http://evilcdn.example.org/",
            "http://example.com.evil.net/",
            "http://8.8.4.4/",
        ):
            with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
                sanitize_url(url, policy)

    def test_idna_and_ipv6_entries_normalized(self) -> None:
        policy = SanitizePolicy(allowed_hosts=["bücher.example", "2001:4860:4860:0::8888", "*.xn--bcher-kva.example"])
        self.assertEqual(
            policy.allowed_hosts,
            ("*.xn--bcher-kva.example", "2001:4860:4860::8888", "xn--bcher-kva.example"),
        )
        sanitize_url("https://xn--bcher-kva.example/", policy)
        sanitize_url("https://www.Bücher.example/", policy)
        sanitize_url("https://[2001:4860:4860::8888]/", policy)

    def test_private_check_applies_to_allowlisted_hosts(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://127.0.0.1/", policy)

    def test_rejects_bad_entries(self) -> None:
        bad = [
            (),
            "example.com",
            ["example.com", 3],
            ["*.10.0.0.1"],
            ["*."],
            [""],
            ["bad host"],
            ["exa_mple.com"],
            ["123"],
        ]
        for hosts in bad:
            with self.subTest(hosts=hosts), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(allowed_hosts=hosts)


class TestSanitizePolicyValidation(unittest.TestCase):
    def test_schemes_normalized(self) -> None:
        self.assertEqual(SanitizePolicy(allowed_schemes=["HTTPS", "http", "https"]).allowed_schemes, ("http", "https"))

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"allowed_schemes": ()},
            {"allowed_schemes": "https"},
            {"allowed_schemes": ("ftp",)},
            {"allowed_schemes": (1,)},
            {"reject_private": 1},
            {"sort_query": None},
            {"keep_fragment": "yes"},
            {"max_length": 0},
            {"max_length": -5},
            {"max_length": True},
            {"max_length": 10.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(UrlSanitizeError):
                SanitizePolicy(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlSanitizeError, ValueError))


class TestSanitizeUrls(unittest.TestCase):
    def test_sorted_and_deduplicated(self) -> None:
        results = sanitize_urls(
            [
                "https://b.example/",
                "http://A.example:80",
                "https://b.example:443/",
                "http://a.example/?y=1&x=2",
            ]
        )
        self.assertEqual(
            [result.url for result in results],
            ["http://a.example/", "http://a.example/?x=2&y=1", "https://b.example/"],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(sanitize_urls([]), ())
        self.assertEqual(sanitize_urls(iter(())), ())

    def test_error_names_index(self) -> None:
        with self.assertRaisesRegex(UrlSanitizeError, r"^urls\[1\]: host '10\.0\.0\.1' is not a public address$"):
            sanitize_urls(["http://example.com/", "http://10.0.0.1/"])
        with self.assertRaisesRegex(UrlSanitizeError, r"^urls\[0\]: url must be a str"):
            sanitize_urls([None])

    def test_applies_policy(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("example.com",))
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["http://example.com/", "http://other.example/"], policy)

    def test_rejects_non_iterable(self) -> None:
        for urls in ("http://example.com/", b"http://example.com/", 5, None):
            with self.subTest(urls=urls), self.assertRaises(UrlSanitizeError):
                sanitize_urls(urls)


class TestIsPublicIp(unittest.TestCase):
    def test_classification(self) -> None:
        cases = {
            "8.8.8.8": True,
            "1.1.1.1": True,
            "2606:4700:4700::1111": True,
            "10.0.0.1": False,
            "192.0.2.1": False,
            "::ffff:10.0.0.1": False,
            "::ffff:8.8.8.8": True,
            "2001:0:4136:e378:8000:63bf:f5ff:fffe": False,
        }
        for text, expected in cases.items():
            with self.subTest(address=text):
                self.assertIs(is_public_ip(ipaddress.ip_address(text)), expected)


if __name__ == "__main__":
    unittest.main()
