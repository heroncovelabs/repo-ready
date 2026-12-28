import unittest

from repo_ready.d28d_url_sanitize_132 import (
    MAX_URL_LENGTH,
    SanitizedUrl,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)

HOSTS = ["example.com", "*.example.org"]


def clean(url: str, hosts=HOSTS) -> str:
    return sanitize_url(url, allowed_hosts=hosts).url


class TestNormalization(unittest.TestCase):
    def test_parts(self) -> None:
        self.assertEqual(
            sanitize_url("HTTPS://Example.COM.:443/a?b=2&a=1#frag", allowed_hosts=HOSTS),
            SanitizedUrl(
                "https://example.com/a?a=1&b=2", "https", "example.com", 443, "/a", (("a", "1"), ("b", "2"))
            ),
        )

    def test_ports(self) -> None:
        self.assertEqual(clean("http://example.com:80"), "http://example.com/")
        self.assertEqual(clean("http://example.com:443"), "http://example.com:443/")
        self.assertEqual(clean("http://example.com:1/"), "http://example.com:1/")
        self.assertEqual(clean("http://example.com:65535/"), "http://example.com:65535/")

    def test_query_order_is_stable_for_repeated_keys(self) -> None:
        self.assertEqual(clean("http://example.com/?z&b=2&a=&b=1"), "http://example.com/?a=&b=2&b=1&z")
        self.assertEqual(clean("http://example.com/?"), "http://example.com/")

    def test_path_and_escapes(self) -> None:
        self.assertEqual(clean("http://example.com/a/%2e%2E/b/./c%2f%7e"), "http://example.com/b/c%2F~")
        self.assertEqual(clean("http://example.com/a/b/.."), "http://example.com/a/")
        self.assertEqual(clean("http://example.com/../.."), "http://example.com/")

    def test_is_idempotent(self) -> None:
        once = clean("http://A.example.org/x/../y?q=%41+%2b&p")
        self.assertEqual(clean(once), once)

    def test_public_ip_literals(self) -> None:
        self.assertEqual(clean("http://8.8.8.8/", ["8.8.8.8"]), "http://8.8.8.8/")
        for entry in ("2606:4700::1111", "[2606:4700::1111]"):
            self.assertEqual(
                clean("http://[2606:4700:0::1111]:8080", [entry]), "http://[2606:4700::1111]:8080/"
            )

    def test_length_limit(self) -> None:
        url = "http://example.com/".ljust(MAX_URL_LENGTH, "a")
        self.assertEqual(clean(url), url)
        with self.assertRaises(UrlSanitizeError):
            clean(url + "a")


class TestRejection(unittest.TestCase):
    def assert_rejected(self, url, hosts=HOSTS) -> None:
        with self.subTest(url=url), self.assertRaises(UrlSanitizeError):
            sanitize_url(url, allowed_hosts=hosts)

    def test_malformed(self) -> None:
        for url in (
            "", None, b"http://example.com", "example.com", "//example.com", "http:/example.com",
            "ftp://example.com", "http://", "http:///x", " http://example.com", "http://example.com\n",
            "http://exa mple.com", "http://example.com\\@evil.test", "http://user@example.com",
            "http://example.com:", "http://example.com:0", "http://example.com:65536",
            "http://example.com:08", "http://example.com:x", "http://example..com", "http://example.com..",
            "http://-a.example.org", "http://%65xample.com", "http://example.com/%zz",
            "http://example.com/%2", "http://example.com/a#b#c", "http://example.com/?a=1&&b=2",
            "http://example.com/?a=1&", "http://example.com/?=1", "http://[example.com]", "http://[::1",
            "http://\u212aexample.com",
        ):
            self.assert_rejected(url)

    def test_allowlist_is_exact(self) -> None:
        for host in ("evil.test", "a.example.com", "example.com.evil.test", "example.org", "badexample.org"):
            self.assert_rejected(f"http://{host}/")

    def test_private_addresses_even_when_allowlisted(self) -> None:
        for host in (
            "127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1",
            "0.0.0.0", "224.0.0.1", "255.255.255.255", "[::1]", "[::]", "[fe80::1]", "[fc00::1]",
            "[ff02::1]", "[::ffff:127.0.0.1]", "[64:ff9b::7f00:1]", "[2002:7f00:1::]",
        ):
            self.assert_rejected(f"http://{host}/", [host])

    def test_disguised_and_local_hosts(self) -> None:
        for host in ("2130706433", "127.1", "0x7f000001", "0177.0.0.1", "127.0.0.01"):
            self.assert_rejected(f"http://{host}/")
        for host in ("localhost", "a.localhost"):
            self.assert_rejected(f"http://{host}/", ["example.com", "*.localhost"])

    def test_bad_allowlists(self) -> None:
        for hosts in (
            [], "example.com", None, [""], [1], ["example.com", "a b"], ["example.com:80"],
            ["http://example.com"], ["*"], ["*."], ["*.8.8.8.8"],
        ):
            self.assert_rejected("http://example.com/", hosts)


class TestResolver(unittest.TestCase):
    def resolve(self, addresses) -> str:
        return sanitize_url("http://example.com", allowed_hosts=HOSTS, resolver=lambda _: addresses).url

    def test_public_addresses_pass(self) -> None:
        self.assertEqual(self.resolve(["8.8.8.8", "2606:4700::1111"]), "http://example.com/")

    def test_rejects_private_empty_or_invalid_results(self) -> None:
        for addresses in (["8.8.8.8", "10.0.0.1"], [], ["nope"], [1]):
            with self.subTest(addresses=addresses), self.assertRaises(UrlSanitizeError):
                self.resolve(addresses)

    def test_lookup_failure(self) -> None:
        def fail(_: str) -> list[str]:
            raise OSError("no such host")

        with self.assertRaises(UrlSanitizeError):
            sanitize_url("http://example.com", allowed_hosts=HOSTS, resolver=fail)


class TestBatch(unittest.TestCase):
    def test_sorted_and_unique(self) -> None:
        urls = ["http://example.com/b", "http://example.com/a", "HTTP://EXAMPLE.com:80/b"]
        results = sanitize_urls(urls, allowed_hosts=iter(HOSTS))
        self.assertEqual([r.url for r in results], ["http://example.com/a", "http://example.com/b"])

    def test_empty_and_invalid(self) -> None:
        self.assertEqual(sanitize_urls([], allowed_hosts=HOSTS), [])
        for urls in ("http://example.com", None, ["http://example.com", ""]):
            with self.subTest(urls=urls), self.assertRaises(UrlSanitizeError):
                sanitize_urls(urls, allowed_hosts=HOSTS)


if __name__ == "__main__":
    unittest.main()
