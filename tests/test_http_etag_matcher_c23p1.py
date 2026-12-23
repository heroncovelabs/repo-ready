import unittest

from repo_ready.http_etag_matcher_c23p1 import (
    ETag,
    if_none_match_passes,
    parse_etag,
    parse_if_none_match,
    strong_compare,
    weak_compare,
)


class TestParse(unittest.TestCase):
    def test_strong_and_weak(self) -> None:
        self.assertEqual(parse_etag('"abc"'), ETag("abc", False))
        self.assertEqual(parse_etag('W/"abc"'), ETag("abc", True))
        self.assertEqual(parse_etag('""'), ETag("", False))
        self.assertEqual(str(parse_etag('W/"x"')), 'W/"x"')

    def test_invalid(self) -> None:
        for bad in ["", "abc", '"abc', 'abc"', '"a"b"', "W/abc", 'w/"a"', '"a b"',
                    '"a\tb"', '"', ' "a"', 'W/ "a"']:
            with self.assertRaises(ValueError, msg=bad):
                parse_etag(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_etag(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_if_none_match(1)  # type: ignore[arg-type]


class TestCompare(unittest.TestCase):
    def test_matrix(self) -> None:
        self.assertTrue(strong_compare('"1"', '"1"'))
        self.assertFalse(strong_compare('W/"1"', 'W/"1"'))
        self.assertFalse(strong_compare('W/"1"', '"1"'))
        self.assertFalse(strong_compare('"1"', '"2"'))
        self.assertTrue(weak_compare('W/"1"', 'W/"1"'))
        self.assertTrue(weak_compare('W/"1"', '"1"'))
        self.assertTrue(weak_compare('"1"', '"1"'))
        self.assertFalse(weak_compare('W/"1"', '"2"'))

    def test_case_sensitive_and_objects(self) -> None:
        self.assertFalse(weak_compare('"a"', '"A"'))
        self.assertTrue(strong_compare(ETag("a"), '"a"'))

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            weak_compare("bad", '"a"')


class TestIfNoneMatch(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(parse_if_none_match(" * "), "*")
        self.assertEqual(
            parse_if_none_match('"a", W/"b" ,"c,d"'),
            [ETag("a"), ETag("b", True), ETag("c,d")],
        )

    def test_parse_invalid(self) -> None:
        for bad in ["", "  ", "a", '"a",', ',"a"', '"a" "b"', '"a",,"b"', '"a', '*, "a"',
                    '"a"x']:
            with self.assertRaises(ValueError, msg=bad):
                parse_if_none_match(bad)

    def test_evaluate(self) -> None:
        self.assertFalse(if_none_match_passes('"a", "b"', '"b"'))
        self.assertFalse(if_none_match_passes('W/"b"', '"b"'))
        self.assertFalse(if_none_match_passes('"b"', 'W/"b"'))
        self.assertTrue(if_none_match_passes('"a"', '"b"'))
        self.assertFalse(if_none_match_passes("*", '"b"'))
        self.assertTrue(if_none_match_passes("*", None))
        self.assertTrue(if_none_match_passes('"a"', None))

    def test_evaluate_invalid(self) -> None:
        with self.assertRaises(ValueError):
            if_none_match_passes("", '"a"')
        with self.assertRaises(ValueError):
            if_none_match_passes("", None)
        with self.assertRaises(ValueError):
            if_none_match_passes('"a"', "bad")


if __name__ == "__main__":
    unittest.main()
