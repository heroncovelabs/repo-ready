import unittest

from repo_ready.etag_conditional_evaluator_s23p1 import (
    PreconditionDecision,
    evaluate_preconditions,
)

OK = PreconditionDecision(200)
NOT_MODIFIED = PreconditionDecision(304, "If-None-Match")
MATCH_FAILED = PreconditionDecision(412, "If-Match")
NONE_MATCH_FAILED = PreconditionDecision(412, "If-None-Match")


class TestIfMatch(unittest.TestCase):
    def test_strong_comparison(self) -> None:
        cases = (
            ('"v1"', '"v1"', OK),
            ('"v1"', '"v2"', MATCH_FAILED),
            ('"v1"', '"V1"', MATCH_FAILED),
            ('W/"v1"', '"v1"', MATCH_FAILED),
            ('"v1"', 'W/"v1"', MATCH_FAILED),
            ('W/"v1"', 'W/"v1"', MATCH_FAILED),
        )
        for current, header, expected in cases:
            with self.subTest(current=current, header=header):
                self.assertEqual(evaluate_preconditions("PUT", current, if_match=header), expected)

    def test_any_listed_tag_may_match(self) -> None:
        self.assertEqual(evaluate_preconditions("PATCH", '"c"', if_match='"a", "b", "c"'), OK)

    def test_wildcard_requires_a_representation(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match=" * "), OK)
        self.assertEqual(evaluate_preconditions("PUT", None, if_match="*"), MATCH_FAILED)

    def test_missing_representation_matches_no_tag(self) -> None:
        self.assertEqual(evaluate_preconditions("DELETE", None, if_match='"v1"'), MATCH_FAILED)

    def test_empty_list_fails(self) -> None:
        for header in ("", " \t", ",,"):
            with self.subTest(header=header):
                self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match=header), MATCH_FAILED)


class TestIfNoneMatch(unittest.TestCase):
    def test_weak_comparison(self) -> None:
        for current in ('"v1"', 'W/"v1"'):
            for header in ('"v1"', 'W/"v1"'):
                with self.subTest(current=current, header=header):
                    self.assertEqual(
                        evaluate_preconditions("GET", current, if_none_match=header), NOT_MODIFIED
                    )

    def test_status_depends_on_method(self) -> None:
        cases = (
            ("GET", NOT_MODIFIED),
            ("HEAD", NOT_MODIFIED),
            ("get", NOT_MODIFIED),
            ("PUT", NONE_MATCH_FAILED),
            ("POST", NONE_MATCH_FAILED),
            ("PATCH", NONE_MATCH_FAILED),
            ("DELETE", NONE_MATCH_FAILED),
        )
        for method, expected in cases:
            with self.subTest(method=method):
                self.assertEqual(
                    evaluate_preconditions(method, '"v1"', if_none_match='"v0", "v1"'), expected
                )

    def test_no_match_proceeds(self) -> None:
        for header in ('"v2"', '"v2", W/"v3"', ""):
            with self.subTest(header=header):
                self.assertEqual(evaluate_preconditions("GET", '"v1"', if_none_match=header), OK)

    def test_wildcard_guards_creation(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_none_match="*"), OK)
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_none_match="*"), NONE_MATCH_FAILED)
        self.assertEqual(evaluate_preconditions("GET", '"v1"', if_none_match="*"), NOT_MODIFIED)


class TestPrecedence(unittest.TestCase):
    def test_no_headers_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"'), OK)
        self.assertEqual(evaluate_preconditions("PUT", None), OK)

    def test_failed_if_match_wins(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_match='"v0"', if_none_match='"v1"')
        self.assertEqual(decision, MATCH_FAILED)

    def test_passed_if_match_still_evaluates_if_none_match(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_match='"v1"', if_none_match='"v1"')
        self.assertEqual(decision, NOT_MODIFIED)

    def test_methods_that_ignore_preconditions(self) -> None:
        for method in ("CONNECT", "OPTIONS", "TRACE"):
            with self.subTest(method=method):
                decision = evaluate_preconditions(method, '"v1"', if_match="bad", if_none_match="*")
                self.assertEqual(decision, OK)


class TestParsing(unittest.TestCase):
    def test_commas_and_backslashes_are_part_of_a_tag(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"a,b"', if_match='"x", "a,b"'), OK)
        self.assertEqual(evaluate_preconditions("PUT", '"b"', if_match='"a,b"'), MATCH_FAILED)
        self.assertEqual(evaluate_preconditions("PUT", '"a\\"', if_match='"a\\"'), OK)

    def test_empty_elements_and_whitespace_are_tolerated(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match=' ,\t"v0" ,, "v1", '), OK)

    def test_empty_opaque_tag(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '""', if_none_match='""'), NOT_MODIFIED)

    def test_malformed_headers_raise(self) -> None:
        malformed = ("v1", '"v1', 'w/"v1"', '"v1" "v2"', '*, "v1"', '"a b"', '"v1"\n', " " * 10000 + "x")
        for name in ("if_match", "if_none_match"):
            for header in malformed:
                with self.subTest(name=name, header=header[:20]):
                    with self.assertRaises(ValueError):
                        evaluate_preconditions("GET", '"v1"', **{name: header})

    def test_malformed_second_header_raises_even_if_first_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "If-None-Match"):
            evaluate_preconditions("GET", '"v1"', if_match='"v0"', if_none_match="bad")

    def test_malformed_current_etag_raises(self) -> None:
        for current in ("v1", "", "*", '"a", "b"'):
            with self.subTest(current=current):
                with self.assertRaises(ValueError):
                    evaluate_preconditions("GET", current)


class TestDecision(unittest.TestCase):
    def test_proceed_and_to_dict(self) -> None:
        self.assertTrue(OK.proceed)
        self.assertFalse(NOT_MODIFIED.proceed)
        self.assertEqual(MATCH_FAILED.to_dict(), {"status": 412, "failed_header": "If-Match"})


if __name__ == "__main__":
    unittest.main()
