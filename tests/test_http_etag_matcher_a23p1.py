import dataclasses
import unittest

from repo_ready.http_etag_matcher_a23p1 import (
    ETag,
    if_none_match,
    parse_etag,
    parse_if_none_match,
    strong_compare,
    weak_compare,
)


class TestParseETag(unittest.TestCase):
    def test_strong_and_weak(self) -> None:
        self.assertEqual(parse_etag('"abc"'), ETag("abc"))
        self.assertEqual(parse_etag('W/"abc"'), ETag("abc", weak=True))

    def test_allowed_opaque_characters(self) -> None:
        for opaque in ("", "a,b", "a\\b", "!#~*", "W/x", "\x80\xff"):
            with self.subTest(opaque=opaque):
                self.assertEqual(parse_etag(f'"{opaque}"'), ETag(opaque))

    def test_ignores_surrounding_whitespace(self) -> None:
        self.assertEqual(parse_etag(' \tW/"a" \t'), ETag("a", weak=True))

    def test_rejects_malformed_values(self) -> None:
        values = (
            "", "*", "abc", '"abc', 'abc"', '"', 'w/"a"', 'W "a"', 'W/ "a"', "W/a",
            '"a b"', '"a"b"', '"a\tb"', '"a\x7f"', '"\u0100"', '"a"\n', '"a", "b"',
            None, b'"a"',
        )
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_etag(value)

    def test_round_trips_through_str(self) -> None:
        for value in ('"abc"', 'W/"abc"', '""'):
            with self.subTest(value=value):
                self.assertEqual(str(parse_etag(value)), value)

    def test_constructor_validates_fields(self) -> None:
        for args in (('a"b',), ("a b",), (None,), ("a", 1)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    ETag(*args)

    def test_is_immutable_and_hashable(self) -> None:
        tag = ETag("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            tag.opaque = "b"
        self.assertEqual(len({tag, ETag("a"), ETag("a", weak=True)}), 2)


class TestComparison(unittest.TestCase):
    def test_rfc_9110_comparison_table(self) -> None:
        table = (
            ('W/"1"', 'W/"1"', False, True),
            ('W/"1"', 'W/"2"', False, False),
            ('W/"1"', '"1"', False, True),
            ('"1"', '"1"', True, True),
        )
        for left, right, strong, weak in table:
            for first, second in ((left, right), (right, left)):
                with self.subTest(first=first, second=second):
                    self.assertIs(strong_compare(first, second), strong)
                    self.assertIs(weak_compare(first, second), weak)

    def test_accepts_parsed_tags(self) -> None:
        self.assertTrue(strong_compare(ETag("a"), '"a"'))
        self.assertTrue(weak_compare('"a"', ETag("a", weak=True)))

    def test_is_case_sensitive(self) -> None:
        self.assertFalse(strong_compare('"a"', '"A"'))
        self.assertFalse(weak_compare('"a"', '"A"'))

    def test_rejects_malformed_operands(self) -> None:
        for compare in (strong_compare, weak_compare):
            with self.subTest(compare=compare.__name__):
                with self.assertRaises(ValueError):
                    compare('"a"', "a")


class TestParseIfNoneMatch(unittest.TestCase):
    def test_wildcard(self) -> None:
        for header in ("*", " \t* "):
            with self.subTest(header=header):
                self.assertIsNone(parse_if_none_match(header))

    def test_list_preserves_order(self) -> None:
        self.assertEqual(
            parse_if_none_match('"a", W/"b" ,\t"c"'),
            (ETag("a"), ETag("b", weak=True), ETag("c")),
        )

    def test_commas_inside_tags(self) -> None:
        self.assertEqual(parse_if_none_match('"a,b",","'), (ETag("a,b"), ETag(",")))

    def test_ignores_empty_elements(self) -> None:
        self.assertEqual(parse_if_none_match(', ,"a",, "b",'), (ETag("a"), ETag("b")))
        for header in ("", "  ", ",", " , "):
            with self.subTest(header=header):
                self.assertEqual(parse_if_none_match(header), ())

    def test_rejects_malformed_headers(self) -> None:
        headers = (
            "a", '"a" "b"', '"a""b"', '"a";"b"', '"a", b', '"a', '*, "a"', '"a", *',
            "**", "*,", 'w/"a"', '"a"\r\n', None,
        )
        for header in headers:
            with self.subTest(header=header):
                with self.assertRaises(ValueError):
                    parse_if_none_match(header)


class TestIfNoneMatch(unittest.TestCase):
    def test_absent_header_passes(self) -> None:
        self.assertTrue(if_none_match(None, '"a"'))
        self.assertTrue(if_none_match(None, None))

    def test_matching_tag_fails_using_weak_comparison(self) -> None:
        for header, current in (
            ('"a"', '"a"'),
            ('W/"a"', '"a"'),
            ('"a"', 'W/"a"'),
            ('W/"a"', ETag("a", weak=True)),
            ('"x", "a"', '"a"'),
        ):
            with self.subTest(header=header, current=current):
                self.assertFalse(if_none_match(header, current))

    def test_non_matching_tags_pass(self) -> None:
        for header in ('"b"', 'W/"b", "c"', ""):
            with self.subTest(header=header):
                self.assertTrue(if_none_match(header, '"a"'))

    def test_wildcard_depends_on_existence(self) -> None:
        self.assertFalse(if_none_match("*", '"a"'))
        self.assertFalse(if_none_match("*", None, exists=True))
        self.assertTrue(if_none_match("*", None))
        self.assertTrue(if_none_match("*", None, exists=False))

    def test_listed_tags_pass_without_current_etag(self) -> None:
        self.assertTrue(if_none_match('"a"', None))
        self.assertTrue(if_none_match('"a"', None, exists=True))

    def test_quoted_asterisk_is_not_wildcard(self) -> None:
        self.assertTrue(if_none_match('"*"', '"a"'))
        self.assertFalse(if_none_match('"*"', '"*"'))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            if_none_match("a", '"a"')
        with self.assertRaises(ValueError):
            if_none_match('"a", junk', '"a"')
        with self.assertRaises(ValueError):
            if_none_match(None, "a")
        with self.assertRaises(ValueError):
            if_none_match("*", '"a"', exists=False)


if __name__ == "__main__":
    unittest.main()
