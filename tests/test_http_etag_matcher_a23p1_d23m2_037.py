import unittest

from repo_ready.http_etag_matcher_a23p1_d23m2_037 import (
    ETag,
    ETagError,
    if_none_match_passes,
    if_none_match_status,
    parse_etag,
    parse_if_none_match,
    strong_compare,
    weak_compare,
)


class TestParse(unittest.TestCase):
    def test_strong_weak(self) -> None:
        self.assertEqual(parse_etag('"abc"'), ETag("abc", False))
        self.assertEqual(parse_etag('W/"abc"'), ETag("abc", True))
        self.assertEqual(parse_etag('""'), ETag("", False))
        self.assertEqual(str(parse_etag('W/"x"')), 'W/"x"')

    def test_invalid(self) -> None:
        for bad in ["abc", '"abc', 'abc"', 'w/"a"', 'W/abc', '"a"b', '"a b"', '"a"x"', "", ' "a"']:
            with self.assertRaises(ETagError, msg=bad):
                parse_etag(bad)
        with self.assertRaises(ETagError):
            parse_etag(None)  # type: ignore[arg-type]

    def test_list(self) -> None:
        self.assertIsNone(parse_if_none_match(" * "))
        self.assertEqual(
            parse_if_none_match('"a", W/"b" ,"c,d"'),
            [ETag("a"), ETag("b", True), ETag("c,d")],
        )

    def test_list_invalid(self) -> None:
        for bad in ["", "  ", '"a",', ',"a"', '"a",,"b"', '"a" "b"', '*, "a"', "**", 'a']:
            with self.assertRaises(ETagError, msg=bad):
                parse_if_none_match(bad)


class TestCompare(unittest.TestCase):
    def test_table(self) -> None:
        w1, w2, s1, s2 = ETag("1", True), ETag("2", True), ETag("1"), ETag("2")
        self.assertTrue(weak_compare(w1, w1))
        self.assertFalse(weak_compare(w1, w2))
        self.assertTrue(weak_compare(w1, s1))
        self.assertFalse(weak_compare(w1, s2))
        self.assertFalse(strong_compare(w1, w1))
        self.assertFalse(strong_compare(w1, s1))
        self.assertTrue(strong_compare(s1, s1))
        self.assertFalse(strong_compare(s1, s2))


class TestIfNoneMatch(unittest.TestCase):
    def test_passes(self) -> None:
        self.assertFalse(if_none_match_passes('"a"', '"a"'))
        self.assertFalse(if_none_match_passes('W/"a"', '"a"'))
        self.assertFalse(if_none_match_passes('"x", "a"', 'W/"a"'))
        self.assertTrue(if_none_match_passes('"x"', '"a"'))
        self.assertFalse(if_none_match_passes("*", '"a"'))
        self.assertTrue(if_none_match_passes("*", None))
        self.assertTrue(if_none_match_passes('"a"', None))

    def test_errors(self) -> None:
        with self.assertRaises(ETagError):
            if_none_match_passes("bad", '"a"')
        with self.assertRaises(ETagError):
            if_none_match_passes('"a"', "bad")

    def test_status(self) -> None:
        self.assertEqual(if_none_match_status('"a"', '"a"', "get"), 304)
        self.assertEqual(if_none_match_status('"a"', '"a"', "HEAD"), 304)
        self.assertEqual(if_none_match_status('"a"', '"a"', "PUT"), 412)
        self.assertIsNone(if_none_match_status('"b"', '"a"', "GET"))
        with self.assertRaises(ETagError):
            if_none_match_status('"a"', '"a"', "")


if __name__ == "__main__":
    unittest.main()
