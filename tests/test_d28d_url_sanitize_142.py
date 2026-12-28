import unittest

from repo_ready.d28d_url_sanitize_142 import (
    MAX_URL_LENGTH,
    SanitizedUrl,
    UrlSanitizeError,
    sanitize_url,
)


class HappyPathTests(unittest.TestCase):
    def test_returns_sanitized_url_dataclass(self) -> None:
        result = sanitize_url("https://example.com/path")
        self.assertIsInstance(result, SanitizedUrl)
        self.assertEqual(result.scheme, "https")
        self.assertEqual(result.host, "example.com")
        self.assertIsNone(result.port)
        self.assertEqual(result.path, "/path")
        self.assertEqual(result.query, ())

    def test_canonical_url_property_and_str(self) -> None:
        result = sanitize_url("https://example.com/a")
        self.assertEqual(result.url, "https://example.com/a")
        self.assertEqual(str(result), "https://example.com/a")

    def test_scheme_and_host_are_lowercased(self) -> None:
        self.assertEqual(sanitize_url("HTTP://Example.COM/X").url, "http://example.com/X")

    def test_default_ports_are_dropped(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:80/").url, "http://example.com/")
        self.assertEqual(sanitize_url("https://example.com:443/").url, "https://example.com/")

    def test_non_default_port_is_kept(self) -> None:
        result = sanitize_url("https://example.com:8443/")
        self.assertEqual(result.port, 8443)
        self.assertEqual(result.url, "https://example.com:8443/")

    def test_http_on_443_keeps_port(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:443/").port, 443)

    def test_empty_path_becomes_slash(self) -> None:
        self.assertEqual(sanitize_url("https://example.com").path, "/")
        self.assertEqual(sanitize_url("https://example.com?x=1").path, "/")

    def test_fragment_is_dropped(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a#frag").url, "https://example.com/a")

    def test_trailing_dot_on_host_is_removed(self) -> None:
        self.assertEqual(sanitize_url("https://example.com./").host, "example.com")

    def test_query_pairs_are_sorted(self) -> None:
        result = sanitize_url("https://example.com/?b=2&a=9&a=1")
        self.assertEqual(result.query, (("a", "1"), ("a", "9"), ("b", "2")))
        self.assertEqual(result.url, "https://example.com/?a=1&a=9&b=2")

    def test_query_order_is_deterministic_across_permutations(self) -> None:
        one = sanitize_url("https://example.com/?x=1&y=2&z=3")
        two = sanitize_url("https://example.com/?z=3&x=1&y=2")
        self.assertEqual(one, two)
        self.assertEqual(one.url, two.url)

    def test_blank_query_value_is_kept(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/?a=").query, (("a", ""),))

    def test_query_value_is_reencoded(self) -> None:
        self.assertEqual(
            sanitize_url("https://example.com/?q=a%20b").url,
            "https://example.com/?q=a+b",
        )

    def test_empty_query_marker_is_omitted(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a?").url, "https://example.com/a")

    def test_dot_segments_are_resolved(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a/./b/../c").path, "/a/c")

    def test_dot_dot_cannot_escape_root(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/../../x").path, "/x")

    def test_trailing_slash_is_preserved(self) -> None:
        self.assertEqual(sanitize_url("https://example.com/a/").path, "/a/")
        self.assertEqual(sanitize_url("https://example.com/a/b/..").path, "/a/")

    def test_allowlist_exact_match_passes(self) -> None:
        result = sanitize_url("https://API.example.com/x", allowed_hosts=["api.example.com"])
        self.assertEqual(result.host, "api.example.com")

    def test_allowlist_accepts_tuple_set_and_frozenset(self) -> None:
        for container in (("example.com",), {"example.com"}, frozenset({"example.com"})):
            with self.subTest(container=type(container).__name__):
                sanitize_url("https://example.com/", allowed_hosts=container)

    def test_allowlist_entries_are_normalized(self) -> None:
        sanitize_url("https://example.com/", allowed_hosts=[" Example.COM "])

    def test_allow_private_permits_loopback(self) -> None:
        self.assertEqual(
            sanitize_url("http://127.0.0.1:8000/", allow_private=True).url,
            "http://127.0.0.1:8000/",
        )

    def test_public_ip_literal_is_allowed(self) -> None:
        self.assertEqual(sanitize_url("https://8.8.8.8/").host, "8.8.8.8")

    def test_ipv6_literal_is_canonical_and_bracketed(self) -> None:
        result = sanitize_url("http://[2606:4700:0:0:0:0:0:1111]:8080/")
        self.assertEqual(result.host, "2606:4700::1111")
        self.assertEqual(result.url, "http://[2606:4700::1111]:8080/")

    def test_legacy_ipv4_spellings_are_resolved(self) -> None:
        self.assertEqual(sanitize_url("https://0x8.8.8.8/", allow_private=True).host, "8.8.8.8")
        self.assertEqual(sanitize_url("https://134744072/").host, "8.8.8.8")

    def test_url_at_max_length_is_accepted(self) -> None:
        prefix = "https://example.com/?q="
        url = prefix + "a" * (MAX_URL_LENGTH - len(prefix))
        self.assertEqual(len(url), MAX_URL_LENGTH)
        sanitize_url(url)

    def test_port_boundaries_are_accepted(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)


class InvalidInputTests(unittest.TestCase):
    def assertRejects(self, url: str, **kwargs: object) -> None:
        with self.assertRaises(UrlSanitizeError, msg=repr(url)):
            sanitize_url(url, **kwargs)  # type: ignore[arg-type]

    def test_empty_url_rejected(self) -> None:
        self.assertRejects("")

    def test_missing_host_rejected(self) -> None:
        self.assertRejects("https:///path")

    def test_only_scheme_rejected(self) -> None:
        self.assertRejects("https://")

    def test_non_http_scheme_rejected(self) -> None:
        for url in ("ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)", "example.com"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_userinfo_rejected(self) -> None:
        self.assertRejects("https://user:pass@example.com/")

    def test_whitespace_and_control_rejected(self) -> None:
        for url in ("https://exa mple.com/", "https://example.com/\n", "https://example.com/\x00"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_backslash_rejected(self) -> None:
        self.assertRejects("https://example.com\\@evil.com/")

    def test_non_ascii_rejected(self) -> None:
        self.assertRejects("https://exämple.com/")

    def test_over_max_length_rejected(self) -> None:
        url = "https://example.com/?q=" + "a" * MAX_URL_LENGTH
        self.assertRejects(url)

    def test_invalid_hostname_rejected(self) -> None:
        for url in ("https://-bad.com/", "https://bad_name.com/", "https://a..b/", "https://.a.com/"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_overlong_label_rejected(self) -> None:
        self.assertRejects("https://" + "a" * 64 + ".com/")

    def test_port_out_of_range_rejected(self) -> None:
        for url in ("http://example.com:0/", "http://example.com:65536/"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_huge_port_rejected_without_overflow(self) -> None:
        self.assertRejects("http://example.com:" + "9" * 5000 + "/")

    def test_non_decimal_port_rejected(self) -> None:
        for url in ("http://example.com:x/", "http://example.com:+80/", "http://example.com:/", "http://example.com:-1/"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_unclosed_ipv6_rejected(self) -> None:
        self.assertRejects("http://[::1/")

    def test_invalid_ipv6_rejected(self) -> None:
        self.assertRejects("http://[2001:db8:::1]/", allow_private=True)

    def test_ipv6_zone_identifier_rejected(self) -> None:
        self.assertRejects("http://[fe80::1%25eth0]/", allow_private=True)

    def test_invalid_legacy_ipv4_rejected(self) -> None:
        self.assertRejects("http://0x/", allow_private=True)

    def test_localhost_names_rejected(self) -> None:
        for url in ("http://localhost/", "http://LOCALHOST./", "http://api.localhost/"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_private_and_reserved_ipv4_rejected(self) -> None:
        for url in (
            "http://127.0.0.1/",
            "http://10.0.0.5/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0/",
            "http://100.64.0.1/",
            "http://224.0.0.1/",
            "http://240.0.0.1/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
        ):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_private_ipv6_rejected(self) -> None:
        for url in ("http://[::1]/", "http://[fc00::1]/", "http://[fe80::1]/", "http://[::]/"):
            with self.subTest(url=url):
                self.assertRejects(url)

    def test_ipv4_mapped_private_rejected(self) -> None:
        self.assertRejects("http://[::ffff:10.1.2.3]/")

    def test_allow_private_must_be_bool(self) -> None:
        for value in (1, 0, "yes", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    sanitize_url("https://example.com/", allow_private=value)  # type: ignore[arg-type]

    def test_url_must_be_str(self) -> None:
        for value in (None, b"https://example.com/", 123, ["https://example.com/"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    sanitize_url(value)  # type: ignore[arg-type]

    def test_allowlist_wrong_container_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_url("https://example.com/", allowed_hosts="example.com")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sanitize_url("https://example.com/", allowed_hosts=42)  # type: ignore[arg-type]

    def test_allowlist_entry_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            sanitize_url("https://example.com/", allowed_hosts=[["example.com"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            sanitize_url("https://example.com/", allowed_hosts=[None])  # type: ignore[list-item]

    def test_empty_allowlist_rejected(self) -> None:
        for value in ([], (), set(), frozenset()):
            with self.subTest(value=value):
                with self.assertRaises(UrlSanitizeError):
                    sanitize_url("https://example.com/", allowed_hosts=value)

    def test_invalid_allowlist_entry_rejected(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com/", allowed_hosts=["bad host"])
        with self.assertRaises(UrlSanitizeError):
            sanitize_url("https://example.com/", allowed_hosts=[""])

    def test_host_not_in_allowlist_rejected(self) -> None:
        self.assertRejects("https://evil.com/", allowed_hosts=["example.com"])

    def test_subdomain_not_matched_by_parent_allowlist(self) -> None:
        self.assertRejects("https://api.example.com/", allowed_hosts=["example.com"])

    def test_allowlist_checked_before_private_is_still_enforced(self) -> None:
        self.assertRejects("http://127.0.0.1/", allowed_hosts=["example.com"], allow_private=True)


class SanitizedUrlDataclassTests(unittest.TestCase):
    def test_is_frozen(self) -> None:
        result = sanitize_url("https://example.com/")
        with self.assertRaises(AttributeError):
            result.host = "other.com"  # type: ignore[misc]

    def test_equal_inputs_produce_equal_results(self) -> None:
        self.assertEqual(
            sanitize_url("https://Example.com/a?b=1&a=2"),
            sanitize_url("https://example.com/a?a=2&b=1"),
        )


if __name__ == "__main__":
    unittest.main()
