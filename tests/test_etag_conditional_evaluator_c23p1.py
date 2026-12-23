import unittest

from repo_ready.etag_conditional_evaluator_c23p1 import (
    ETagError,
    evaluate_preconditions as ev,
    parse_condition,
    parse_etag,
)


class TestParse(unittest.TestCase):
    def test_etag(self) -> None:
        self.assertEqual(parse_etag('"a"'), (False, "a"))
        self.assertEqual(parse_etag('W/"a"'), (True, "a"))
        self.assertEqual(parse_etag('""'), (False, ""))

    def test_bad_etag(self) -> None:
        for bad in ["a", '"a', 'w/"a"', '"a"b', '"a"b"', "", "*", ' "a"']:
            with self.assertRaises(ETagError, msg=bad):
                parse_etag(bad)
        with self.assertRaises(ETagError):
            parse_etag(None)  # type: ignore[arg-type]

    def test_condition(self) -> None:
        self.assertIsNone(parse_condition(" * "))
        self.assertEqual(parse_condition('"a" , W/"b"'), [(False, "a"), (True, "b")])

    def test_bad_condition(self) -> None:
        for bad in ["", "  ", '"a",', ',"a"', '"a",,"b"', '"a" "b"', "**", "x", '*,"a"']:
            with self.assertRaises(ETagError, msg=bad):
                parse_condition(bad)
        with self.assertRaises(ETagError):
            parse_condition(5)  # type: ignore[arg-type]


class TestIfMatch(unittest.TestCase):
    def test_match(self) -> None:
        self.assertEqual(ev('"a"', if_match='"a"'), 200)
        self.assertEqual(ev('"a"', if_match='"b", "a"'), 200)
        self.assertEqual(ev('"a"', if_match="*"), 200)

    def test_fail(self) -> None:
        self.assertEqual(ev('"a"', if_match='"b"'), 412)
        self.assertEqual(ev(None, if_match="*"), 412)
        self.assertEqual(ev(None, if_match='"a"'), 412)

    def test_strong_comparison(self) -> None:
        self.assertEqual(ev('W/"a"', if_match='"a"'), 412)
        self.assertEqual(ev('"a"', if_match='W/"a"'), 412)
        self.assertEqual(ev('W/"a"', if_match='W/"a"'), 412)
        self.assertEqual(ev('W/"a"', if_match="*"), 200)

    def test_case_sensitive(self) -> None:
        self.assertEqual(ev('"a"', if_match='"A"'), 412)


class TestIfNoneMatch(unittest.TestCase):
    def test_get_head_304(self) -> None:
        for m in ("GET", "HEAD", "get"):
            self.assertEqual(ev('"a"', if_none_match='"a"', method=m), 304)

    def test_unsafe_412(self) -> None:
        for m in ("PUT", "POST", "DELETE", "patch"):
            self.assertEqual(ev('"a"', if_none_match='"a"', method=m), 412)

    def test_no_match(self) -> None:
        self.assertEqual(ev('"a"', if_none_match='"b"'), 200)
        self.assertEqual(ev('"a"', if_none_match='"b", "c"', method="PUT"), 200)

    def test_weak_comparison(self) -> None:
        self.assertEqual(ev('W/"a"', if_none_match='"a"'), 304)
        self.assertEqual(ev('"a"', if_none_match='W/"a"'), 304)

    def test_star(self) -> None:
        self.assertEqual(ev('"a"', if_none_match="*"), 304)
        self.assertEqual(ev('"a"', if_none_match="*", method="PUT"), 412)
        self.assertEqual(ev(None, if_none_match="*", method="PUT"), 200)

    def test_missing_resource(self) -> None:
        self.assertEqual(ev(None, if_none_match='"a"'), 200)


class TestCombined(unittest.TestCase):
    def test_no_headers(self) -> None:
        self.assertEqual(ev('"a"'), 200)
        self.assertEqual(ev(None), 200)

    def test_if_match_failure_first(self) -> None:
        self.assertEqual(ev('"a"', '"b"', '"a"'), 412)

    def test_if_match_passes_then_none_match(self) -> None:
        self.assertEqual(ev('"a"', '"a"', '"a"'), 304)
        self.assertEqual(ev('"a"', '"a"', '"a"', "PUT"), 412)
        self.assertEqual(ev('"a"', '"a"', '"b"'), 200)


class TestInvalid(unittest.TestCase):
    def test_errors(self) -> None:
        with self.assertRaises(ETagError):
            ev("bad")
        with self.assertRaises(ETagError):
            ev('"a"', if_match="")
        with self.assertRaises(ETagError):
            ev('"a"', if_none_match="x")
        with self.assertRaises(ETagError):
            ev('"a"', method="")
        with self.assertRaises(ETagError):
            ev('"a"', method=None)  # type: ignore[arg-type]

    def test_invalid_header_even_if_other_decides(self) -> None:
        with self.assertRaises(ETagError):
            ev('"a"', if_match='"b"', if_none_match="x")

    def test_deterministic(self) -> None:
        self.assertEqual(ev('"a"', '"a"', '"b"'), ev('"a"', '"a"', '"b"'))


if __name__ == "__main__":
    unittest.main()
