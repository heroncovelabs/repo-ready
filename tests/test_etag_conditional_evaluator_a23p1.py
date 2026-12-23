import unittest

from repo_ready.etag_conditional_evaluator_a23p1 import (
    EntityTag,
    PreconditionDecision,
    evaluate_preconditions,
    parse_etag,
    parse_etag_list,
)


class TestParsing(unittest.TestCase):
    def test_strong_weak_and_empty_tags(self) -> None:
        self.assertEqual(parse_etag('"abc"'), EntityTag("abc"))
        self.assertEqual(parse_etag('W/"abc"'), EntityTag("abc", weak=True))
        self.assertEqual(parse_etag('""'), EntityTag(""))

    def test_malformed_tags(self) -> None:
        for value in ("", "abc", '"abc', 'w/"a"', '"a b"', '"a"b"', ' "a"', '"a"\n'):
            with self.subTest(value=value):
                self.assertIsNone(parse_etag(value))

    def test_list_with_whitespace_and_empty_elements(self) -> None:
        self.assertEqual(
            parse_etag_list(' , "a" ,,\tW/"b", '),
            (EntityTag("a"), EntityTag("b", weak=True)),
        )

    def test_comma_inside_tag_is_not_a_separator(self) -> None:
        self.assertEqual(parse_etag_list('"a,b"'), (EntityTag("a,b"),))

    def test_wildcard(self) -> None:
        self.assertEqual(parse_etag_list(" * "), "*")

    def test_malformed_lists(self) -> None:
        values = ("", " ", ",", "a", '"a" "b"', '"a", b', '*, "a"', '"a",*')
        for value in values:
            with self.subTest(value=value):
                self.assertIsNone(parse_etag_list(value))


class TestEvaluatePreconditions(unittest.TestCase):
    def assert_status(
        self,
        status: int,
        method: str,
        current: str | None,
        **headers: str,
    ) -> None:
        with self.subTest(method=method, current=current, **headers):
            decision = evaluate_preconditions(method, current, **headers)
            self.assertEqual(decision.status, status)

    def test_no_headers_proceeds(self) -> None:
        decision = evaluate_preconditions("PUT", '"a"')
        self.assertEqual(decision, PreconditionDecision(200))
        self.assertTrue(decision.proceed)

    def test_if_match(self) -> None:
        self.assert_status(200, "PUT", '"a"', if_match='"a"')
        self.assert_status(200, "PUT", '"a"', if_match='"x", "a"')
        self.assert_status(200, "DELETE", '"a"', if_match="*")
        self.assert_status(412, "PUT", '"a"', if_match='"x"')
        self.assert_status(412, "GET", '"a"', if_match='"x"')
        self.assert_status(412, "PUT", None, if_match='"a"')
        self.assert_status(412, "PUT", None, if_match="*")

    def test_if_match_uses_strong_comparison(self) -> None:
        self.assert_status(412, "PUT", '"a"', if_match='W/"a"')
        self.assert_status(412, "PUT", 'W/"a"', if_match='"a"')
        self.assert_status(412, "PUT", 'W/"a"', if_match='W/"a"')
        self.assert_status(200, "PUT", 'W/"a"', if_match="*")

    def test_if_none_match_on_safe_methods(self) -> None:
        for method in ("GET", "HEAD"):
            self.assert_status(304, method, '"a"', if_none_match='"a"')
            self.assert_status(304, method, '"a"', if_none_match="*")
            self.assert_status(200, method, '"a"', if_none_match='"x"')

    def test_if_none_match_on_other_methods(self) -> None:
        for method in ("PUT", "POST", "PATCH", "DELETE", "get"):
            self.assert_status(412, method, '"a"', if_none_match='"a"')
        self.assert_status(412, "PUT", '"a"', if_none_match="*")
        self.assert_status(200, "PUT", None, if_none_match="*")
        self.assert_status(200, "GET", None, if_none_match='"a"')

    def test_if_none_match_uses_weak_comparison(self) -> None:
        self.assert_status(304, "GET", '"a"', if_none_match='W/"a"')
        self.assert_status(304, "GET", 'W/"a"', if_none_match='"a"')
        self.assert_status(304, "GET", 'W/"a"', if_none_match='W/"a"')

    def test_if_match_takes_precedence(self) -> None:
        self.assertEqual(
            evaluate_preconditions(
                "GET", '"a"', if_match='"x"', if_none_match='"a"'
            ),
            PreconditionDecision(412, "If-Match"),
        )
        self.assertEqual(
            evaluate_preconditions(
                "GET", '"a"', if_match='"a"', if_none_match='"a"'
            ),
            PreconditionDecision(304, "If-None-Match"),
        )

    def test_malformed_headers(self) -> None:
        self.assertEqual(
            evaluate_preconditions("PUT", '"a"', if_match="a"),
            PreconditionDecision(400, "If-Match"),
        )
        self.assertEqual(
            evaluate_preconditions("GET", '"a"', if_match='"x"', if_none_match=""),
            PreconditionDecision(400, "If-None-Match"),
        )

    def test_methods_that_ignore_preconditions(self) -> None:
        for method in ("CONNECT", "OPTIONS", "TRACE"):
            self.assert_status(200, method, '"a"', if_match='"x"', if_none_match="*")
            self.assert_status(200, method, '"a"', if_match="bad")

    def test_invalid_current_etag_raises(self) -> None:
        for current in ("", "a", "*"):
            with self.subTest(current=current):
                with self.assertRaises(ValueError):
                    evaluate_preconditions("GET", current)


if __name__ == "__main__":
    unittest.main()
