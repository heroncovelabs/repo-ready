import dataclasses
import unittest

from repo_ready.d28d_url_sanitize_102 import (
    BatchResult,
    Rejection,
    SanitizedUrl,
    SanitizePolicy,
    UrlSanitizeError,
    sanitize_many,
    sanitize_url,
)


def canonical(url: str, policy: SanitizePolicy | None = None) -> str:
    return sanitize_url(url, policy).url


class TestNormalization(unittest.TestCase):
    def test_components(self) -> None:
        result = sanitize_url("HTTPS://Example.COM:8443/a/b?z=1&a=2#frag")
        self.assertEqual(
            result,
            SanitizedUrl(
                url="https://example.com:8443/a/b?a=2&z=1",
                scheme="https",
                host="example.com",
                port=8443,
                path="/a/b",
                query=(("a", "2"), ("z", "1")),
            ),
        )

    def test_default_ports_removed(self) -> None:
        self.assertEqual(canonical("http://example.com:80/"), "http://example.com/")
        self.assertEqual(canonical("https://example.com:443/"), "https://example.com/")
        self.assertEqual(canonical("http://example.com:443/"), "http://example.com:443/")
        self.assertIsNone(sanitize_url("https://example.com:443").port)

    def test_port_boundaries(self) -> None:
        self.assertEqual(sanitize_url("http://example.com:1/").port, 1)
        self.assertEqual(sanitize_url("http://example.com:65535/").port, 65535)

    def test_empty_path_becomes_root(self) -> None:
        self.assertEqual(canonical("http://example.com"), "http://example.com/")
        self.assertEqual(canonical("http://example.com?"), "http://example.com/")

    def test_dot_segments(self) -> None:
        cases = {
            "http://example.com/a/b/../c": "http://example.com/a/c",
            "http://example.com/a/./b/": "http://example.com/a/b/",
            "http://example.com/a/b/..": "http://example.com/a/",
            "http://example.com/../../etc": "http://example.com/etc",
            "http://example.com/a/%2e%2E/b": "http://example.com/b",
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(canonical(url), expected)

    def test_percent_escapes(self) -> None:
        self.assertEqual(canonical("http://example.com/%7euser/%2f%41"), "http://example.com/~user/%2FA")
        self.assertEqual(canonical("http://example.com/café"), "http://example.com/caf%C3%A9")

    def test_query_sorted_and_reencoded(self) -> None:
        result = sanitize_url("http://example.com/?b=2&a=x+y&b=1&flag&c=%2F")
        self.assertEqual(result.query, (("a", "x y"), ("b", "1"), ("b", "2"), ("c", "/"), ("flag", "")))
        self.assertEqual(result.url, "http://example.com/?a=x%20y&b=1&b=2&c=%2F&flag=")

    def test_fragment_dropped(self) -> None:
        self.assertEqual(canonical("http://example.com/p#section"), "http://example.com/p")

    def test_idna_and_trailing_dot(self) -> None:
        self.assertEqual(sanitize_url("http://Bücher.example./").host, "xn--bcher-kva.example")

    def test_surrounding_whitespace_stripped(self) -> None:
        self.assertEqual(canonical("  http://example.com/x \n"), "http://example.com/x")

    def test_public_ip_literals(self) -> None:
        self.assertEqual(canonical("http://8.8.8.8/"), "http://8.8.8.8/")
        result = sanitize_url("http://[2001:4860:0:0::8888]:8080/")
        self.assertEqual(result.host, "2001:4860::8888")
        self.assertEqual(result.url, "http://[2001:4860::8888]:8080/")

    def test_idempotent(self) -> None:
        first = canonical("HTTP://Example.com:80/a/../b/%7e?y=2&x=1")
        self.assertEqual(canonical(first), first)

    def test_result_is_frozen(self) -> None:
        result = sanitize_url("http://example.com/")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.url = "http://evil.test/"  # type: ignore[misc]


class TestRejections(unittest.TestCase):
    def assert_rejected(self, url: object, message: str, policy: SanitizePolicy | None = None) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url(url, policy)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string(self) -> None:
        for value in (None, 42, b"http://example.com/"):
            with self.subTest(value=value):
                self.assert_rejected(value, "url must be a string")

    def test_empty(self) -> None:
        for value in ("", "   ", "\t\n"):
            with self.subTest(value=value):
                self.assert_rejected(value, "url is empty")

    def test_max_length_boundary(self) -> None:
        policy = SanitizePolicy(max_length=30)
        url = "http://example.com/" + "a" * 11
        self.assertEqual(len(url), 30)
        self.assertEqual(canonical(url, policy), url)
        self.assert_rejected(url + "a", "url exceeds 30 characters", policy)

    def test_forbidden_characters(self) -> None:
        for url in ("http://exa mple.com/", "http://example.com/\x00", "http:\\\\example.com\\", "http://example.com/\x7f"):
            with self.subTest(url=url):
                self.assert_rejected(url, "url contains whitespace, control characters or backslashes")

    def test_malformed_escape(self) -> None:
        for url in ("http://example.com/%zz", "http://example.com/?a=%4", "http://example.com/%"):
            with self.subTest(url=url):
                self.assert_rejected(url, "url contains a malformed percent-escape")

    def test_scheme(self) -> None:
        for url in ("ftp://example.com/", "file:///etc/passwd", "javascript:alert(1)", "example.com/path", "//example.com/"):
            with self.subTest(url=url):
                self.assert_rejected(url, "url scheme must be http or https")

    def test_credentials_not_leaked(self) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url("https://admin:hunter2@example.com/")
        self.assertEqual(str(ctx.exception), "url must not contain credentials")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assert_rejected("http://user@example.com/", "url must not contain credentials")

    def test_missing_host(self) -> None:
        for url in ("http:///path", "http:example.com", "https://:8080/"):
            with self.subTest(url=url):
                self.assert_rejected(url, "url has no host")

    def test_malformed_port_or_brackets(self) -> None:
        for url in ("http://example.com:99999/", "http://example.com:abc/", "http://[::1/"):
            with self.subTest(url=url):
                self.assert_rejected(url, "url is malformed")
        self.assert_rejected("http://example.com:0/", "url port must be between 1 and 65535")

    def test_invalid_hostnames(self) -> None:
        for url in (
            "http://-bad.example/",
            "http://bad-.example/",
            "http://under_score.example/",
            "http://a..b/",
            "http://" + "a" * 64 + ".example/",
            "http://%65xample.com/",
        ):
            with self.subTest(url=url):
                self.assert_rejected(url, "host is not a valid hostname")

    def test_host_length_boundary(self) -> None:
        name = ".".join(["a" * 63] * 3 + ["b" * 61])
        self.assertEqual(len(name), 253)
        self.assertEqual(sanitize_url(f"http://{name}/").host, name)
        self.assert_rejected(f"http://{name}b/", "host is not a valid hostname")

    def test_ambiguous_numeric_hosts(self) -> None:
        for url in ("http://2130706433/", "http://0x7f000001/", "http://127.1/", "http://0177.0.0.1/", "http://example.123/"):
            with self.subTest(url=url):
                self.assert_rejected(url, "host is an ambiguous numeric address")

    def test_bracketed_non_ipv6(self) -> None:
        self.assert_rejected("http://[127.0.0.1]/", "url is malformed")


class TestSsrf(unittest.TestCase):
    PRIVATE = (
        "http://127.0.0.1/",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://[::1]/",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[ff02::1]/",
        "http://localhost/",
        "http://LOCALHOST:8080/",
        "http://api.localhost/",
    )

    def test_private_hosts_rejected(self) -> None:
        for url in self.PRIVATE:
            with self.subTest(url=url):
                with self.assertRaises(UrlSanitizeError) as ctx:
                    sanitize_url(url)
                self.assertEqual(str(ctx.exception), "host is private or local")

    def test_allow_private_opt_in(self) -> None:
        policy = SanitizePolicy(allow_private=True)
        for url in self.PRIVATE:
            with self.subTest(url=url):
                sanitize_url(url, policy)
        self.assertEqual(canonical("http://[0:0::1]:8080/", policy), "http://[::1]:8080/")


class TestAllowlist(unittest.TestCase):
    def test_exact_and_wildcard(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("Example.com", "*.cdn.example.org", "8.8.8.8"))
        for url in ("http://example.com/", "http://img.cdn.example.org/", "http://a.b.cdn.example.org/", "http://8.8.8.8/"):
            with self.subTest(url=url):
                sanitize_url(url, policy)
        for url in ("http://www.example.com/", "http://cdn.example.org/", "http://evilcdn.example.org/", "http://example.com.evil.test/"):
            with self.subTest(url=url):
                with self.assertRaises(UrlSanitizeError) as ctx:
                    sanitize_url(url, policy)
                self.assertEqual(str(ctx.exception), "host is not in the allowlist")

    def test_allowlist_does_not_bypass_ssrf(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("127.0.0.1",))
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url("http://127.0.0.1/", policy)
        self.assertEqual(str(ctx.exception), "host is private or local")

    def test_entries_normalized_sorted_and_deduplicated(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("b.example", "Bücher.example", "a.example.", "B.EXAMPLE", "0:0::1"))
        self.assertEqual(policy.allowed_hosts, ("::1", "a.example", "b.example", "xn--bcher-kva.example"))

    def test_empty_allowlist_allows_all(self) -> None:
        self.assertEqual(SanitizePolicy().allowed_hosts, ())
        sanitize_url("http://anything.example/")


class TestPolicyValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            SanitizePolicy(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)

    def test_allowed_hosts_type(self) -> None:
        self.assert_invalid("allowed_hosts must be a tuple of strings", allowed_hosts=["example.com"])
        self.assert_invalid("allowed_hosts must be a tuple of strings", allowed_hosts="example.com")

    def test_allowed_hosts_entries(self) -> None:
        for entry in ("", 5, None):
            with self.subTest(entry=entry):
                self.assert_invalid("allowed_hosts entries must be non-empty strings", allowed_hosts=(entry,))
        self.assert_invalid("host is not a valid hostname", allowed_hosts=("bad host",))
        self.assert_invalid("allowed_hosts wildcards must name a domain", allowed_hosts=("*.10.0.0.1",))

    def test_allow_private_type(self) -> None:
        self.assert_invalid("allow_private must be a bool", allow_private=1)

    def test_max_length(self) -> None:
        for value in (0, -1, True, 1.5, "10"):
            with self.subTest(value=value):
                self.assert_invalid("max_length must be a positive integer", max_length=value)
        self.assertEqual(SanitizePolicy(max_length=1).max_length, 1)

    def test_policy_argument_type(self) -> None:
        with self.assertRaises(UrlSanitizeError) as ctx:
            sanitize_url("http://example.com/", {"allow_private": True})  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "policy must be a SanitizePolicy")


class TestBatch(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(sanitize_many([]), BatchResult((), ()))

    def test_sorted_deduplicated_and_rejections_in_order(self) -> None:
        result = sanitize_many(
            [
                "https://b.example/",
                None,
                "HTTPS://A.example:443/x/../",
                "http://127.0.0.1/",
                "https://b.example/#dup",
                "",
            ]
        )
        self.assertEqual([item.url for item in result.accepted], ["https://a.example/", "https://b.example/"])
        self.assertEqual(
            result.rejected,
            (
                Rejection(1, "url must be a string"),
                Rejection(3, "host is private or local"),
                Rejection(5, "url is empty"),
            ),
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        urls = ["http://c.example/?b=1&a=2", "http://a.example/", "http://b.example/"]
        first = sanitize_many(urls)
        self.assertEqual(first.accepted, sanitize_many(list(reversed(urls))).accepted)
        self.assertEqual(first, sanitize_many(iter(urls)))

    def test_policy_applied(self) -> None:
        policy = SanitizePolicy(allowed_hosts=("a.example",))
        result = sanitize_many(("http://a.example/", "http://b.example/"), policy)
        self.assertEqual([item.host for item in result.accepted], ["a.example"])
        self.assertEqual(result.rejected, (Rejection(1, "host is not in the allowlist"),))

    def test_invalid_container(self) -> None:
        for value in ("http://example.com/", b"http://example.com/", 5, None):
            with self.subTest(value=value):
                with self.assertRaises(UrlSanitizeError) as ctx:
                    sanitize_many(value)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), "urls must be an iterable of strings")

    def test_invalid_policy_raises_before_processing(self) -> None:
        with self.assertRaises(UrlSanitizeError):
            sanitize_many(["http://example.com/"], policy="strict")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
