import dataclasses
import unittest

from repo_ready.url_query_canonicalizer import (
    DEFAULT_PORTS,
    UNRESERVED,
    CanonicalQuery,
    UrlCanonicalizationError,
    canonicalize_query,
    canonicalize_url,
    normalize_percent_encoding,
    parse_query,
    sort_query,
)


class TestNormalizePercentEncoding(unittest.TestCase):
    def test_decodes_unreserved_characters(self) -> None:
        self.assertEqual(normalize_percent_encoding("%41%42%43"), "ABC")
        self.assertEqual(normalize_percent_encoding("%7euser"), "~user")
        self.assertEqual(normalize_percent_encoding("a%2Db%2Ec%5Fd"), "a-b.c_d")

    def test_uppercases_hex_digits(self) -> None:
        self.assertEqual(normalize_percent_encoding("%2f"), "%2F")
        self.assertEqual(normalize_percent_encoding("%2F"), "%2F")
        self.assertEqual(normalize_percent_encoding("a%3ab"), "a%3Ab")

    def test_encodes_reserved_and_non_ascii(self) -> None:
        self.assertEqual(normalize_percent_encoding("a b"), "a%20b")
        self.assertEqual(normalize_percent_encoding("a+b"), "a%20b")
        self.assertEqual(normalize_percent_encoding("&="), "%26%3D")
        self.assertEqual(normalize_percent_encoding("é"), "%C3%A9")
        self.assertEqual(normalize_percent_encoding("%C3%A9"), "%C3%A9")

    def test_is_idempotent(self) -> None:
        for text in ("a b", "%2f", "é", "~x%7Ey", "a%26b"):
            once = normalize_percent_encoding(text)
            self.assertEqual(normalize_percent_encoding(once), once)

    def test_empty_string(self) -> None:
        self.assertEqual(normalize_percent_encoding(""), "")

    def test_rejects_malformed_encoding(self) -> None:
        for bad in ("%", "%2", "%zz", "abc%4", "%G0"):
            with self.subTest(bad=bad), self.assertRaises(UrlCanonicalizationError):
                normalize_percent_encoding(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            normalize_percent_encoding(None)  # type: ignore[arg-type]

    def test_unreserved_constant(self) -> None:
        self.assertEqual(len(UNRESERVED), 66)
        self.assertIn("~", UNRESERVED)
        self.assertNotIn(" ", UNRESERVED)


class TestParseQuery(unittest.TestCase):
    def test_decodes_pairs_in_input_order(self) -> None:
        self.assertEqual(
            parse_query("b=2&a=1"), (("b", "2"), ("a", "1"))
        )

    def test_leading_question_mark_and_empty_segments(self) -> None:
        self.assertEqual(parse_query("?a=1&&b=2&"), (("a", "1"), ("b", "2")))
        self.assertEqual(parse_query("?"), ())
        self.assertEqual(parse_query(""), ())

    def test_missing_equals_and_extra_equals(self) -> None:
        self.assertEqual(parse_query("flag"), (("flag", ""),))
        self.assertEqual(parse_query("a=b=c"), (("a", "b=c"),))
        self.assertEqual(parse_query("a="), (("a", ""),))

    def test_plus_is_space_and_percent_decoded(self) -> None:
        self.assertEqual(
            parse_query("q=a+b&r=%2F%7E"), (("q", "a b"), ("r", "/~"))
        )

    def test_duplicates_are_kept(self) -> None:
        self.assertEqual(parse_query("a=1&a=1"), (("a", "1"), ("a", "1")))

    def test_rejects_malformed_encoding(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            parse_query("a=%zz")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            parse_query(5)  # type: ignore[arg-type]


class TestSortQuery(unittest.TestCase):
    def test_sorts_by_name_then_value(self) -> None:
        self.assertEqual(
            sort_query([("b", "1"), ("a", "2"), ("a", "1")]),
            (("a", "1"), ("a", "2"), ("b", "1")),
        )

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(
            sort_query(iter([("z", ""), ("a", "")])), (("a", ""), ("z", ""))
        )

    def test_empty(self) -> None:
        self.assertEqual(sort_query([]), ())

    def test_rejects_bad_input(self) -> None:
        for bad in ("a=1", 5, [("a",)], [("a", "b", "c")], [("a", 1)], [None]):
            with self.subTest(bad=bad), self.assertRaises(UrlCanonicalizationError):
                sort_query(bad)


class TestCanonicalizeQuery(unittest.TestCase):
    def test_sorts_parameters(self) -> None:
        self.assertEqual(canonicalize_query("b=2&a=1").query, "a=1&b=2")
        self.assertEqual(canonicalize_query("?b=2&a=1").query, "a=1&b=2")

    def test_normalizes_encoding(self) -> None:
        self.assertEqual(canonicalize_query("q=a+b").query, "q=a%20b")
        self.assertEqual(canonicalize_query("q=%7e").query, "q=~")
        self.assertEqual(canonicalize_query("q=%2f").query, "q=%2F")

    def test_sorts_by_decoded_name(self) -> None:
        # "%61" decodes to "a", so it sorts before "b".
        self.assertEqual(canonicalize_query("%61=1&b=2").query, "a=1&b=2")

    def test_duplicates_are_preserved_and_sorted(self) -> None:
        self.assertEqual(
            canonicalize_query("a=2&a=1&a=2").query, "a=1&a=2&a=2"
        )

    def test_empty_query(self) -> None:
        result = canonicalize_query("")
        self.assertEqual(result.query, "")
        self.assertEqual(result.pairs, ())
        self.assertEqual(str(result), "")

    def test_returns_pairs(self) -> None:
        result = canonicalize_query("b=2&a=1")
        self.assertIsInstance(result, CanonicalQuery)
        self.assertEqual(result.pairs, (("a", "1"), ("b", "2")))

    def test_is_deterministic_and_idempotent(self) -> None:
        first = canonicalize_query("z=1&a=%7E&a=+").query
        second = canonicalize_query("a=%7E&z=1&a=+").query
        self.assertEqual(first, second)
        self.assertEqual(canonicalize_query(first).query, first)

    def test_rejects_malformed_input(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            canonicalize_query("a=%")
        with self.assertRaises(UrlCanonicalizationError):
            canonicalize_query(None)  # type: ignore[arg-type]


class TestCanonicalizeUrl(unittest.TestCase):
    def test_sorts_query_and_strips_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=2&a=1#"),
            "https://example.com/p?a=1&b=2",
        )

    def test_keeps_non_empty_fragment(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/p?b=2&a=1#top"),
            "https://example.com/p?a=1&b=2#top",
        )

    def test_lowercases_scheme_and_host(self) -> None:
        self.assertEqual(
            canonicalize_url("HTTPS://Example.COM/Path"), "https://example.com/Path"
        )

    def test_drops_default_ports(self) -> None:
        self.assertEqual(
            canonicalize_url("http://example.com:80/x"), "http://example.com/x"
        )
        self.assertEqual(
            canonicalize_url("https://example.com:443/x"), "https://example.com/x"
        )
        self.assertEqual(
            canonicalize_url("https://example.com:8443/x"),
            "https://example.com:8443/x",
        )

    def test_keeps_userinfo(self) -> None:
        self.assertEqual(
            canonicalize_url("https://User:pw@Example.com:443/"),
            "https://User:pw@example.com/",
        )

    def test_ipv6_host(self) -> None:
        self.assertEqual(
            canonicalize_url("http://[::1]:80/a?b=1&a=2"), "http://[::1]/a?a=2&b=1"
        )

    def test_no_query(self) -> None:
        self.assertEqual(
            canonicalize_url("https://example.com/a?"), "https://example.com/a"
        )

    def test_equivalent_urls_collapse(self) -> None:
        variants = [
            "https://example.com/s?b=2&a=1",
            "https://EXAMPLE.com/s?a=1&b=2#",
            "https://example.com:443/s?b=%32&a=%31",
        ]
        self.assertEqual({canonicalize_url(v) for v in variants}, {
            "https://example.com/s?a=1&b=2"
        })

    def test_rejects_invalid_urls(self) -> None:
        for bad in ("", "   ", "example.com/p?a=1", "https://example.com/?a=%zz"):
            with self.subTest(bad=bad), self.assertRaises(UrlCanonicalizationError):
                canonicalize_url(bad)

    def test_rejects_bad_port(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            canonicalize_url("https://example.com:abc/")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(UrlCanonicalizationError):
            canonicalize_url(1)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(UrlCanonicalizationError, ValueError))


class TestCanonicalQueryDataclass(unittest.TestCase):
    def test_is_frozen_and_ordered(self) -> None:
        first = CanonicalQuery("a=1", (("a", "1"),))
        second = CanonicalQuery("b=2", (("b", "2"),))
        self.assertLess(first, second)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.query = "x"  # type: ignore[misc]

    def test_default_ports_constant(self) -> None:
        self.assertEqual(DEFAULT_PORTS, {"http": 80, "https": 443})


if __name__ == "__main__":
    unittest.main()
