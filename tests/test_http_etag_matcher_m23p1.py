import unittest

from repo_ready.http_etag_matcher_m23p1 import (
    ETag,
    evaluate_if_none_match,
    parse_etag,
    parse_etag_list,
    strong_compare,
    weak_compare,
)


class TestParseETag(unittest.TestCase):
    def test_strong_and_weak(self) -> None:
        self.assertEqual(parse_etag('"abc"'), ETag("abc"))
        self.assertEqual(parse_etag('W/"abc"'), ETag("abc", weak=True))

    def test_allowed_content(self) -> None:
        for opaque in ("", "a,b", "a\\b", "*", "W/x", "\x80\xff", "!#~"):
            with self.subTest(opaque=opaque):
                self.assertEqual(parse_etag(f'"{opaque}"'), ETag(opaque))

    def test_surrounding_whitespace_ignored(self) -> None:
        self.assertEqual(parse_etag(' \tW/"a" \t'), ETag("a", True))

    def test_malformed_rejected(self) -> None:
        for value in (
            "", "abc", '"abc', 'abc"', 'w/"a"', 'W/ "a"', 'W"a"', "*",
            '"a b"', '"a"b"', '"a", "b"', '"a\x7f"', '"\u0100"', '"a"\n',
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_etag(value)

    def test_wrong_types_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_etag(b'"a"')
        with self.assertRaises(TypeError):
            ETag(1)
        with self.assertRaises(TypeError):
            ETag("a", weak=1)

    def test_constructor_validates_opaque(self) -> None:
        with self.assertRaises(ValueError):
            ETag('a"b')

    def test_str_round_trips(self) -> None:
        for value in ('"abc"', 'W/"abc"', '""'):
            with self.subTest(value=value):
                self.assertEqual(str(parse_etag(value)), value)


class TestParseETagList(unittest.TestCase):
    def test_order_and_weakness_kept(self) -> None:
        self.assertEqual(
            parse_etag_list('"b", W/"a","c"'),
            (ETag("b"), ETag("a", True), ETag("c")),
        )

    def test_comma_inside_quotes(self) -> None:
        self.assertEqual(parse_etag_list('"a,b", "c"'), (ETag("a,b"), ETag("c")))

    def test_empty_elements_skipped(self) -> None:
        self.assertEqual(parse_etag_list(' , "a",, \t,"b", '), (ETag("a"), ETag("b")))
        self.assertEqual(parse_etag_list(""), ())
        self.assertEqual(parse_etag_list(" , "), ())

    def test_malformed_rejected(self) -> None:
        for value in ('"a" "b"', '"a""b"', '"a", b', '"a", "b', "*", '*, "a"'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_etag_list(value)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_etag_list(None)


class TestComparison(unittest.TestCase):
    def test_rfc_9110_table(self) -> None:
        cases = (
            ('W/"1"', 'W/"1"', False, True),
            ('W/"1"', 'W/"2"', False, False),
            ('W/"1"', '"1"', False, True),
            ('"1"', '"1"', True, True),
        )
        for left, right, strong, weak in cases:
            for first, second in ((left, right), (right, left)):
                with self.subTest(left=first, right=second):
                    self.assertIs(strong_compare(first, second), strong)
                    self.assertIs(weak_compare(first, second), weak)

    def test_accepts_etag_objects(self) -> None:
        self.assertTrue(strong_compare(ETag("a"), '"a"'))
        self.assertTrue(weak_compare(ETag("a", True), ETag("a")))

    def test_opaque_is_case_sensitive(self) -> None:
        self.assertFalse(weak_compare('"a"', '"A"'))

    def test_malformed_operand_rejected(self) -> None:
        with self.assertRaises(ValueError):
            strong_compare('"a"', "a")


class TestEvaluateIfNoneMatch(unittest.TestCase):
    def test_absent_header_passes(self) -> None:
        self.assertTrue(evaluate_if_none_match(None, '"a"'))

    def test_weak_comparison_match_fails(self) -> None:
        for header, current in (
            ('"a"', '"a"'),
            ('W/"a"', '"a"'),
            ('"a"', 'W/"a"'),
            ('"x", W/"a"', ETag("a")),
        ):
            with self.subTest(header=header, current=current):
                self.assertFalse(evaluate_if_none_match(header, current))

    def test_no_match_passes(self) -> None:
        self.assertTrue(evaluate_if_none_match('"x", "y"', '"a"'))
        self.assertTrue(evaluate_if_none_match("", '"a"'))

    def test_wildcard(self) -> None:
        self.assertFalse(evaluate_if_none_match(" * ", '"a"'))
        self.assertFalse(evaluate_if_none_match("*", None, exists=True))
        self.assertTrue(evaluate_if_none_match("*", None))
        self.assertTrue(evaluate_if_none_match("*", None, exists=False))

    def test_quoted_asterisk_is_not_wildcard(self) -> None:
        self.assertTrue(evaluate_if_none_match('"*"', '"a"'))

    def test_representation_without_tag(self) -> None:
        self.assertTrue(evaluate_if_none_match('"a"', None, exists=True))

    def test_malformed_header_rejected(self) -> None:
        for header in ("a", '"a", *', '"a", junk'):
            for current in ('"a"', None):
                with self.subTest(header=header, current=current):
                    with self.assertRaises(ValueError):
                        evaluate_if_none_match(header, current)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_if_none_match(1, '"a"')
        with self.assertRaises(ValueError):
            evaluate_if_none_match(None, "a")
        with self.assertRaises(ValueError):
            evaluate_if_none_match("*", '"a"', exists=False)


if __name__ == "__main__":
    unittest.main()
