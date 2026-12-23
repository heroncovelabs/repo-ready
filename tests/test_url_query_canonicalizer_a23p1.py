import unittest

from repo_ready.url_query_canonicalizer_a23p1 import (
    canonicalize_query,
    canonicalize_url,
    normalize_percent_encoding,
)


class TestNormalizePercentEncoding(unittest.TestCase):
    def test_decodes_unreserved_escapes(self) -> None:
        self.assertEqual(normalize_percent_encoding("%41%62%2D%2e%5F%7E%30"), "Ab-._~0")

    def test_uppercases_reserved_escapes(self) -> None:
        self.assertEqual(normalize_percent_encoding("a%2fb%3dc%26d"), "a%2Fb%3Dc%26d")

    def test_keeps_encoded_percent_and_plus(self) -> None:
        self.assertEqual(normalize_percent_encoding("100%25+%2b"), "100%25+%2B")

    def test_encodes_space_and_non_ascii_as_utf8(self) -> None:
        self.assertEqual(normalize_percent_encoding("café bar"), "caf%C3%A9%20bar")

    def test_encodes_delimiters_and_control_characters(self) -> None:
        self.assertEqual(normalize_percent_encoding("a=b&c#\n"), "a%3Db%26c%23%0A")

    def test_extra_safe_characters_are_kept(self) -> None:
        self.assertEqual(normalize_percent_encoding("a=b", extra_safe="="), "a=b")

    def test_keeps_query_safe_characters(self) -> None:
        self.assertEqual(normalize_percent_encoding("!$'()*+,;:@/?"), "!$'()*+,;:@/?")

    def test_empty_string(self) -> None:
        self.assertEqual(normalize_percent_encoding(""), "")

    def test_is_idempotent(self) -> None:
        once = normalize_percent_encoding("x%2fy z%7eü")
        self.assertEqual(normalize_percent_encoding(once), once)

    def test_rejects_malformed_escapes(self) -> None:
        for bad in ("%", "a%2", "%zz", "%2g", "abc%"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_percent_encoding(bad)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_percent_encoding(b"abc")  # type: ignore[arg-type]


class TestCanonicalizeQuery(unittest.TestCase):
    def test_sorts_parameters_by_name(self) -> None:
        self.assertEqual(canonicalize_query("c=3&a=1&b=2"), "a=1&b=2&c=3")

    def test_duplicate_names_sorted_by_value(self) -> None:
        self.assertEqual(canonicalize_query("a=2&b=0&a=1&a=10"), "a=1&a=10&a=2&b=0")

    def test_sorting_uses_normalized_form(self) -> None:
        self.assertEqual(canonicalize_query("%62=1&a=2"), "a=2&b=1")

    def test_sorting_is_case_sensitive(self) -> None:
        self.assertEqual(canonicalize_query("b=1&B=2&a=3"), "B=2&a=3&b=1")

    def test_normalizes_percent_encoding_in_keys_and_values(self) -> None:
        self.assertEqual(canonicalize_query("k%65y=v%61l%2f&x=a b"), "key=val%2F&x=a%20b")

    def test_preserves_bare_key_versus_empty_value(self) -> None:
        self.assertEqual(canonicalize_query("a=&b&a"), "a&a=&b")

    def test_value_may_contain_equals(self) -> None:
        self.assertEqual(canonicalize_query("z=1&token=a=b=="), "token=a=b==&z=1")

    def test_drops_empty_segments(self) -> None:
        self.assertEqual(canonicalize_query("&b=2&&a=1&"), "a=1&b=2")

    def test_empty_query(self) -> None:
        self.assertEqual(canonicalize_query(""), "")
        self.assertEqual(canonicalize_query("&&"), "")

    def test_encoded_delimiters_stay_encoded(self) -> None:
        self.assertEqual(canonicalize_query("q=a%26b%3dc"), "q=a%26b%3Dc")

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        a = canonicalize_query("x=1&y=2&x=0&z")
        b = canonicalize_query("z&x=0&y=2&x=1")
        self.assertEqual(a, b)
        self.assertEqual(a, "x=0&x=1&y=2&z")

    def test_is_idempotent(self) -> None:
        once = canonicalize_query("b=%7e&a=café&a&c=%2f")
        self.assertEqual(canonicalize_query(once), once)

    def test_rejects_empty_parameter_name(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_query("=value&a=1")

    def test_rejects_fragment_delimiter(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_query("a=1#frag")

    def test_rejects_malformed_escape(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_query("a=%G1")

    def test_rejects_non_str(self) -> None:
        for bad in (None, 42, b"a=1", ["a=1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                canonicalize_query(bad)  # type: ignore[arg-type]


class TestCanonicalizeUrl(unittest.TestCase):
    def test_canonicalizes_query(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/path?b=2&a=%7e1"),
            "https://example.com/path?a=~1&b=2",
        )

    def test_strips_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=1&a=2#"),
            "https://example.com/p?a=2&b=1",
        )

    def test_keeps_non_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/?b=1&a=2#Sec%20tion"),
            "https://example.com/?a=2&b=1#Sec%20tion",
        )

    def test_strips_empty_query_marker(self) -> None:
        self.assertEqual(canonicalize_url("https://example.com/p?#"), "https://example.com/p")
        self.assertEqual(canonicalize_url("https://example.com/p?&&"), "https://example.com/p")

    def test_url_without_query(self) -> None:
        self.assertEqual(canonicalize_url("https://example.com/p"), "https://example.com/p")

    def test_preserves_authority_and_path_and_lowercases_scheme(self) -> None:
        self.assertEqual(
            canonicalize_url("HTTP://user@Example.COM:8080/A%2fb?z&y=1"),
            "http://user@Example.COM:8080/A%2fb?y=1&z",
        )

    def test_relative_url(self) -> None:
        self.assertEqual(canonicalize_url("/search?q=a b&lang=en#"), "/search?lang=en&q=a%20b")

    def test_is_idempotent(self) -> None:
        once = canonicalize_url("https://example.com/?b=%e2%82%ac&a=1#")
        self.assertEqual(once, "https://example.com/?a=1&b=%E2%82%AC")
        self.assertEqual(canonicalize_url(once), once)

    def test_rejects_empty_url(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                canonicalize_url(bad)

    def test_rejects_invalid_query(self) -> None:
        with self.assertRaises(ValueError):
            canonicalize_url("https://example.com/?a=%zz")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize_url(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
