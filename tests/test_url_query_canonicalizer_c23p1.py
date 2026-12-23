import unittest

from repo_ready.url_query_canonicalizer_c23p1 import canonicalize_query, canonicalize_url


class TestCanonicalizeQuery(unittest.TestCase):
    def test_sorts_parameters_by_key(self) -> None:
        self.assertEqual(canonicalize_query("b=2&c=3&a=1"), "a=1&b=2&c=3")

    def test_repeated_keys_sorted_by_value(self) -> None:
        self.assertEqual(canonicalize_query("a=z&b=1&a=b&a=a"), "a=a&a=b&a=z&b=1")

    def test_duplicate_parameters_are_kept(self) -> None:
        self.assertEqual(canonicalize_query("a=1&a=1"), "a=1&a=1")

    def test_bare_key_distinct_from_empty_value_and_sorts_first(self) -> None:
        self.assertEqual(canonicalize_query("a=&a&a=x"), "a&a=&a=x")

    def test_sort_is_by_code_point(self) -> None:
        self.assertEqual(canonicalize_query("b=1&B=1&a=1&_=1"), "B=1&_=1&a=1&b=1")

    def test_empty_query(self) -> None:
        self.assertEqual(canonicalize_query(""), "")

    def test_empty_segments_dropped(self) -> None:
        self.assertEqual(canonicalize_query("&&b=2&&a=1&"), "a=1&b=2")
        self.assertEqual(canonicalize_query("&&&"), "")

    def test_decodes_unreserved_escapes(self) -> None:
        self.assertEqual(canonicalize_query("%61%62%2D%2e%5F%7E=%41%7a%30"), "ab-._~=Az0")

    def test_uppercases_reserved_escapes(self) -> None:
        self.assertEqual(canonicalize_query("q=a%2fb%3dc%26d"), "q=a%2Fb%3Dc%26d")

    def test_escaped_and_literal_unreserved_compare_equal(self) -> None:
        self.assertEqual(canonicalize_query("%61=1"), canonicalize_query("a=1"))

    def test_sorting_uses_normalized_keys(self) -> None:
        self.assertEqual(canonicalize_query("b=1&%61=2"), "a=2&b=1")

    def test_encodes_space_and_unsafe_ascii(self) -> None:
        self.assertEqual(canonicalize_query('q=a b"<>'), "q=a%20b%22%3C%3E")

    def test_encodes_non_ascii_as_utf8(self) -> None:
        self.assertEqual(canonicalize_query("name=café"), "name=caf%C3%A9")
        self.assertEqual(canonicalize_query("e=\U0001f600"), "e=%F0%9F%98%80")

    def test_literal_percent_sign_must_be_escaped(self) -> None:
        self.assertEqual(canonicalize_query("p=100%25"), "p=100%25")

    def test_keeps_allowed_literal_characters(self) -> None:
        self.assertEqual(
            canonicalize_query("path=/a/b?c:d@e!$'()*+,;"), "path=/a/b?c:d@e!$'()*+,;"
        )

    def test_plus_is_preserved(self) -> None:
        self.assertEqual(canonicalize_query("q=a+b"), "q=a+b")

    def test_equals_in_value_preserved(self) -> None:
        self.assertEqual(canonicalize_query("token=abc==&a=1"), "a=1&token=abc==")

    def test_empty_key(self) -> None:
        self.assertEqual(canonicalize_query("=v&a=1"), "=v&a=1")

    def test_idempotent(self) -> None:
        raw = "z=%7e&b=a b&a=%2f&a&café=1"
        once = canonicalize_query(raw)
        self.assertEqual(canonicalize_query(once), once)

    def test_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(
            canonicalize_query("c=3&a=1&b=2&a=0"),
            canonicalize_query("a=0&b=2&a=1&c=3"),
        )

    def test_malformed_percent_escapes_raise(self) -> None:
        for raw in ("a=%", "a=%4", "a=%zz", "a=%g1", "%=1", "a=1&b=%2"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "malformed percent-escape"):
                    canonicalize_query(raw)

    def test_lone_surrogate_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot encode"):
            canonicalize_query("a=\ud800")

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, b"a=1", 1, ["a=1"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "query must be a str"):
                    canonicalize_query(value)  # type: ignore[arg-type]


class TestCanonicalizeUrl(unittest.TestCase):
    def test_canonicalizes_query(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=2&a=%7e"),
            "https://example.com/p?a=~&b=2",
        )

    def test_strips_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=2&a=1#"),
            "https://example.com/p?a=1&b=2",
        )

    def test_keeps_non_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=2&a=1#Sec%2f1"),
            "https://example.com/p?a=1&b=2#Sec%2f1",
        )

    def test_strips_empty_query_and_fragment(self) -> None:
        self.assertEqual(canonicalize_url("https://example.com/p?#"), "https://example.com/p")
        self.assertEqual(canonicalize_url("https://example.com/p?&&"), "https://example.com/p")

    def test_url_without_query(self) -> None:
        self.assertEqual(canonicalize_url("https://example.com/a/b"), "https://example.com/a/b")

    def test_lowercases_scheme_but_leaves_authority_and_path_untouched(self) -> None:
        self.assertEqual(
            canonicalize_url("HTTP://User@Example.COM:8080/A%2fB?z=1&y=2"),
            "http://User@Example.COM:8080/A%2fB?y=2&z=1",
        )

    def test_relative_reference(self) -> None:
        self.assertEqual(canonicalize_url("/search?q=a b&a=1#"), "/search?a=1&q=a%20b")

    def test_idempotent(self) -> None:
        once = canonicalize_url("https://example.com/?b=%c3%a9&a=1#")
        self.assertEqual(once, "https://example.com/?a=1&b=%C3%A9")
        self.assertEqual(canonicalize_url(once), once)

    def test_control_characters_raise(self) -> None:
        for url in ("https://example.com/?a=1\n", "https://exa\tmple.com/", "https://x/?a=\x7f"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "control character"):
                    canonicalize_url(url)

    def test_malformed_query_escape_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed percent-escape"):
            canonicalize_url("https://example.com/?a=%zz")

    def test_invalid_url_raises(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_url("http://[::1/?a=1")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "url must be a str"):
            canonicalize_url(b"https://example.com/")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
