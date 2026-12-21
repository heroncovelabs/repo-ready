import unittest

from repo_ready.bot_bridge_origin_allowlist_guard import (
    REASON_CREDENTIALS,
    REASON_INVALID_HOST,
    REASON_INVALID_PORT,
    REASON_MALFORMED_URL,
    REASON_NOT_ALLOWED,
    REASON_REDIRECT,
    REASON_UNSUPPORTED_SCHEME,
    Origin,
    OriginAllowlist,
    OriginGuardError,
    OriginRejectedError,
    assert_not_redirect,
    parse_origin,
    parse_url_origin,
)


def _allowlist() -> OriginAllowlist:
    return OriginAllowlist(
        [
            "https://hooks.example.com",
            "https://bridge.example.org:8443/",
            Origin("http", "127.0.0.1", 8080),
            "https://[2001:db8::1]",
        ]
    )


class TestOrigin(unittest.TestCase):
    def test_normalizes_case_trailing_dot_and_default_port(self) -> None:
        origin = Origin("HTTPS", "Hooks.Example.COM.")
        self.assertEqual(origin, Origin("https", "hooks.example.com", 443))
        self.assertEqual(origin.serialize(), "https://hooks.example.com")

    def test_ip_literals_are_canonical(self) -> None:
        self.assertEqual(Origin("https", "[2001:DB8:0::1]").host, "2001:db8::1")
        self.assertEqual(Origin("wss", "2001:db8::1", 9000).serialize(), "wss://[2001:db8::1]:9000")
        self.assertEqual(Origin("http", "10.0.0.1").port, 80)

    def test_rejects_invalid_parts(self) -> None:
        cases = [
            (("ftp", "example.com"), REASON_UNSUPPORTED_SCHEME),
            ((None, "example.com"), REASON_UNSUPPORTED_SCHEME),
            (("https", ""), REASON_INVALID_HOST),
            (("https", "exa mple.com"), REASON_INVALID_HOST),
            (("https", "-bad.example.com"), REASON_INVALID_HOST),
            (("https", "a..b"), REASON_INVALID_HOST),
            (("https", "127.1"), REASON_INVALID_HOST),
            (("https", "fe80::1%eth0"), REASON_INVALID_HOST),
            (("https", "x" * 64 + ".com"), REASON_INVALID_HOST),
            (("https", "example.com", 0), REASON_INVALID_PORT),
            (("https", "example.com", 65536), REASON_INVALID_PORT),
            (("https", "example.com", True), REASON_INVALID_PORT),
            (("https", "example.com", "443"), REASON_INVALID_PORT),
        ]
        for args, reason in cases:
            with self.subTest(args=args), self.assertRaises(OriginRejectedError) as ctx:
                Origin(*args)
            self.assertEqual(ctx.exception.reason, reason)


class TestParseUrlOrigin(unittest.TestCase):
    def test_extracts_origin_ignoring_path_query_and_fragment(self) -> None:
        self.assertEqual(
            parse_url_origin("HTTPS://Hooks.Example.com:443/v1/events?repo=public#x"),
            Origin("https", "hooks.example.com", 443),
        )
        self.assertEqual(
            parse_url_origin("http://[::1]:8080/"), Origin("http", "::1", 8080)
        )

    def test_rejections_carry_stable_reasons(self) -> None:
        password = "hunter2"
        cases = {
            "": REASON_MALFORMED_URL,
            "https://exa mple.com/": REASON_MALFORMED_URL,
            "https://example.com\\@evil.test/": REASON_MALFORMED_URL,
            "https://example.com/\n": REASON_MALFORMED_URL,
            "https://exämple.com/": REASON_MALFORMED_URL,
            "https://[::1/": REASON_MALFORMED_URL,
            "javascript:alert(1)": REASON_UNSUPPORTED_SCHEME,
            "file:///etc/passwd": REASON_UNSUPPORTED_SCHEME,
            "//example.com/": REASON_UNSUPPORTED_SCHEME,
            "https:example.com": REASON_INVALID_HOST,
            "https:///path": REASON_INVALID_HOST,
            "https://user@example.com/": REASON_CREDENTIALS,
            f"https://bot:{password}@example.com/": REASON_CREDENTIALS,
            "https://@example.com/": REASON_CREDENTIALS,
            "https://example.com%40evil.test/": REASON_INVALID_HOST,
            "https://example.com:/": REASON_INVALID_PORT,
            "https://example.com:0/": REASON_INVALID_PORT,
            "https://example.com:65536/": REASON_INVALID_PORT,
            "https://example.com:0443/": REASON_INVALID_PORT,
            "https://example.com:+443/": REASON_INVALID_PORT,
            "https://example.com:443:1/": REASON_INVALID_PORT,
        }
        for url, reason in cases.items():
            with self.subTest(url=url), self.assertRaises(OriginRejectedError) as ctx:
                parse_url_origin(url)
            self.assertEqual(ctx.exception.reason, reason)

    def test_junk_after_ipv6_host_is_rejected(self) -> None:
        # The reason depends on how strictly the stdlib parser checks brackets.
        with self.assertRaises(OriginRejectedError):
            parse_url_origin("https://[::1]x/")

    def test_non_string_is_malformed(self) -> None:
        for bad in (None, 42, b"https://example.com"):
            with self.subTest(bad=bad), self.assertRaises(OriginRejectedError) as ctx:
                parse_url_origin(bad)
            self.assertEqual(ctx.exception.reason, REASON_MALFORMED_URL)


class TestParseOrigin(unittest.TestCase):
    def test_accepts_bare_origins(self) -> None:
        self.assertEqual(parse_origin("https://example.com/"), Origin("https", "example.com"))
        self.assertEqual(parse_origin("wss://example.com:9000"), Origin("wss", "example.com", 9000))

    def test_rejects_paths_queries_fragments_and_non_strings(self) -> None:
        for bad in ("https://example.com/hook", "https://example.com?x=1", "https://example.com#f", 7):
            with self.subTest(bad=bad), self.assertRaises(OriginGuardError):
                parse_origin(bad)


class TestOriginAllowlist(unittest.TestCase):
    def test_allows_exact_origins(self) -> None:
        allowlist = _allowlist()
        for url in (
            "https://hooks.example.com/graded/private-repo",
            "https://HOOKS.example.com:443/",
            "https://hooks.example.com./x",
            "https://bridge.example.org:8443/events",
            "http://127.0.0.1:8080/",
            "https://[2001:db8:0:0::1]/",
        ):
            with self.subTest(url=url):
                self.assertTrue(allowlist.is_allowed(url))
                self.assertIn(allowlist.check_url(url), allowlist.origins)

    def test_rejects_any_origin_mismatch(self) -> None:
        allowlist = _allowlist()
        for url in (
            "http://hooks.example.com/",
            "wss://hooks.example.com/",
            "https://hooks.example.com:8443/",
            "https://api.hooks.example.com/",
            "https://hooks.example.com.evil.test/",
            "https://example.com/",
            "https://bridge.example.org/",
            "http://127.0.0.1/",
            "http://localhost:8080/",
        ):
            with self.subTest(url=url), self.assertRaises(OriginRejectedError) as ctx:
                allowlist.check_url(url)
            self.assertEqual(ctx.exception.reason, REASON_NOT_ALLOWED)
            self.assertFalse(allowlist.is_allowed(url))

    def test_credentials_rejected_even_for_allowed_host(self) -> None:
        allowlist = _allowlist()
        with self.assertRaises(OriginRejectedError) as ctx:
            allowlist.check_url("https://bot@hooks.example.com/")
        self.assertEqual(ctx.exception.reason, REASON_CREDENTIALS)
        self.assertFalse(allowlist.is_allowed("https://hooks.example.com@evil.test/"))

    def test_origins_are_sorted_and_deduplicated(self) -> None:
        allowlist = OriginAllowlist(
            ["https://b.example.com", "https://a.example.com", "https://A.example.com:443/"]
        )
        self.assertEqual(
            [origin.serialize() for origin in allowlist.origins],
            ["https://a.example.com", "https://b.example.com"],
        )

    def test_invalid_configuration(self) -> None:
        for bad in ([], "https://example.com", [3], ["https://example.com/path"], ["ftp://x.com"]):
            with self.subTest(bad=bad), self.assertRaises(OriginGuardError):
                OriginAllowlist(bad)


class TestAssertNotRedirect(unittest.TestCase):
    def test_allows_non_redirect_responses(self) -> None:
        for status in (100, 200, 204, 404, 500, 599):
            with self.subTest(status=status):
                assert_not_redirect(status, {"Content-Type": "application/json"})
        assert_not_redirect(200)

    def test_rejects_redirect_statuses(self) -> None:
        for status in (300, 301, 302, 303, 307, 308, 399):
            with self.subTest(status=status), self.assertRaises(OriginRejectedError) as ctx:
                assert_not_redirect(status)
            self.assertEqual(ctx.exception.reason, REASON_REDIRECT)

    def test_rejects_location_header_on_any_status(self) -> None:
        for name in ("Location", "location", "LOCATION"):
            with self.subTest(name=name), self.assertRaises(OriginRejectedError) as ctx:
                assert_not_redirect(201, {name: "https://hooks.example.com/"})
            self.assertEqual(ctx.exception.reason, REASON_REDIRECT)

    def test_rejects_invalid_status(self) -> None:
        for bad in (99, 600, True, "302", None, 302.0):
            with self.subTest(bad=bad), self.assertRaises(OriginGuardError) as ctx:
                assert_not_redirect(bad)  # type: ignore[arg-type]
            self.assertNotIsInstance(ctx.exception, OriginRejectedError)


if __name__ == "__main__":
    unittest.main()
