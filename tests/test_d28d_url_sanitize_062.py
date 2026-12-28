import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_062 import (
    MAX_URL_LENGTH,
    SanitizedUrl,
    UrlSanitizeError,
    sanitize_url,
    sanitize_urls,
)


class TestSanitizeUrlHappyPath(unittest.TestCase):
    def test_normalizes_scheme_host_default_port_and_query(self) -> None:
        result = sanitize_url("HTTPS://Example.com:443/a?b=2&a=1#frag")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com/a?a=1&b=2",
                scheme="https",
                host="example.com",
                port=443,
                path="/a",
                query=(("a", "1"), ("b", "2")),
            ),
        )

    def test_empty_path_becomes_slash(self) -> None:
        result = sanitize_url("http://example.com")
        self.assertEqual(result.url, "http://example.com/")
        self.assertEqual(result.path, "/")
        self.assertEqual(result.port, 80)

    def test_non_default_port_is_kept(self) -> None:
        result = sanitize_url("http://example.com:8080/x")
        self.assertEqual(result.url, "http://example.com:8080/x")
        self.assertEqual(result.port, 8080)

    def test_equivalent_queries_normalize_equal(self) -> None:
        first = sanitize_url("https://a.com/p?z=1&m=2&m=1")
        second = sanitize_url("https://a.com/p?m=1&m=2&z=1")
        self.assertEqual(first.url, "https://a.com/p?m=1&m=2&z=1")
        self.assertEqual(first, second)

    def test_blank_query_values_are_kept(self) -> None:
        result = sanitize_url("https://a.com/?b&a=")
        self.assertEqual(result.query, (("a", ""), ("b", "")))
        self.assertEqual(result.url, "https://a.com/?a=&b=")

    def test_allowlist_exact_and_subdomain_match(self) -> None:
        self.assertEqual(
            sanitize_url("https://api.Example.com/", allowed_hosts=["example.com"]).host,
            "api.example.com",
        )
        self.assertEqual(
            sanitize_url("https://example.com/", allowed_hosts=["EXAMPLE.com."]).host,
            "example.com",
        )

    def test_public_ip_literal_is_allowed(self) -> None:
        self.assertEqual(sanitize_url("http://8.8.8.8/").host, "8.8.8.8")

    def test_private_address_allowed_when_opted_in(self) -> None:
        result = sanitize_url("http://10.0.0.1:8080/x", allow_private=True)
        self.assertEqual(result.url, "http://10.0.0.1:8080/x")
        self.assertEqual(sanitize_url("http://localhost/", allow_private=True).host, "localhost")
        self.assertEqual(sanitize_url("http://[::1]/", allow_private=True).url, "http://[::1]/")

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("https://a.com")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.host = "b.com"  # type: ignore[misc]

    def test_max_length_boundary(self) -> None:
        padding = "x" * (MAX_URL_LENGTH - len("https://a.com/?q="))
        url = f"https://a.com/?q={padding}"
        self.assertEqual(len(url), MAX_URL_LENGTH)
        self.assertEqual(sanitize_url(url).host, "a.com")
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(url + "x")


class TestSanitizeUrlErrors(unittest.TestCase):
    def assert_rejected(self, url: object, **kwargs: object) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url(url, **kwargs)  # type: ignore[arg-type]

    def test_non_string_and_empty_input(self) -> None:
        for bad in (None, 3, b"https://a.com", "", "   "):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlSanitizeError, ValueError))

    def test_whitespace_control_and_backslash(self) -> None:
        for bad in ("https://a.com/ x", "https://a.com/\n", "https://a.com\\x", "https://a.com/\x7f"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_unsupported_scheme(self) -> None:
        for bad in ("ftp://a.com/", "file:///etc/passwd", "javascript:alert(1)", "a.com/path"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_missing_host(self) -> None:
        for bad in ("http://", "https:///path", "https://:443/"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_user_information_rejected(self) -> None:
        self.assert_rejected("https://user:pass@a.com/")
        self.assert_rejected("https://user@a.com/")

    def test_port_out_of_range(self) -> None:
        self.assert_rejected("http://a.com:0/")
        self.assert_rejected("http://a.com:99999/")
        self.assert_rejected("http://a.com:abc/")

    def test_malformed_host(self) -> None:
        for bad in ("https://exa_mple.com/", "https://-a.com/", "https://a..com/", "https://[zz]/"):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_localhost_and_private_ranges_rejected_by_default(self) -> None:
        for bad in (
            "http://localhost/",
            "http://api.localhost/",
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://192.168.0.5/",
            "http://172.16.0.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
            "http://[::1]/",
            "http://[fe80::1]/",
        ):
            with self.subTest(bad=bad):
                self.assert_rejected(bad)

    def test_private_range_edges_for_172_block(self) -> None:
        self.assertEqual(sanitize_url("http://172.15.255.255/").host, "172.15.255.255")
        self.assertEqual(sanitize_url("http://172.32.0.1/").host, "172.32.0.1")
        self.assert_rejected("http://172.16.0.0/")
        self.assert_rejected("http://172.31.255.255/")

    def test_allowlist_still_applies_with_allow_private(self) -> None:
        self.assert_rejected("http://127.0.0.1/", allowed_hosts=["example.com"], allow_private=True)
        self.assertEqual(
            sanitize_url("http://127.0.0.1/", allowed_hosts=["127.0.0.1"], allow_private=True).host,
            "127.0.0.1",
        )

    def test_valid_call_after_refused_call(self) -> None:
        self.assert_rejected("ftp://a.com/")
        self.assertEqual(sanitize_url("https://a.com/").url, "https://a.com/")

    def test_host_outside_allowlist(self) -> None:
        self.assert_rejected("https://evil-example.com/", allowed_hosts=["example.com"])
        self.assert_rejected("https://example.com.evil.org/", allowed_hosts=["example.com"])

    def test_invalid_allowlist(self) -> None:
        for bad in ([], [""], ["   "], ["a.com/path"], ["a.com:443"], [3], "a.com"):
            with self.subTest(bad=bad):
                self.assert_rejected("https://a.com/", allowed_hosts=bad)


class TestSanitizeUrls(unittest.TestCase):
    def test_dedupes_and_sorts_by_normalized_url(self) -> None:
        result = sanitize_urls(
            ["https://b.com", "https://a.com/?b=1&a=2", "https://a.com/?a=2&b=1", "HTTP://a.com:80/"]
        )
        self.assertEqual(
            [item.url for item in result],
            ["http://a.com/", "https://a.com/?a=2&b=1", "https://b.com/"],
        )

    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(sanitize_urls([]), ())
        self.assertEqual(sanitize_urls(iter(())), ())

    def test_generator_input(self) -> None:
        result = sanitize_urls(u for u in ("https://z.com", "https://y.com"))
        self.assertEqual([item.host for item in result], ["y.com", "z.com"])

    def test_allowlist_and_private_apply_to_each(self) -> None:
        result = sanitize_urls(
            ["https://a.example.com/", "https://example.com/"], allowed_hosts=["example.com"]
        )
        self.assertEqual([item.host for item in result], ["a.example.com", "example.com"])
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["https://example.com/", "http://127.0.0.1/"])
        self.assertEqual(
            len(sanitize_urls(["http://127.0.0.1/"], allow_private=True)), 1
        )

    def test_one_bad_entry_fails_whole_batch(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["https://a.com/", "ftp://a.com/"])
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls(["https://a.com/", None])  # type: ignore[list-item]

    def test_bare_string_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_urls("https://a.com/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
