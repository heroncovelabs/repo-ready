import unittest
from dataclasses import FrozenInstanceError

from repo_ready.etag_conditional_evaluator import (
    EntityTag,
    PreconditionDecision,
    evaluate_preconditions,
    parse_etag,
    parse_etag_list,
)

PROCEED = PreconditionDecision(200)
IF_MATCH_FAILED = PreconditionDecision(412, "If-Match")
NOT_MODIFIED = PreconditionDecision(304, "If-None-Match")
NONE_MATCH_FAILED = PreconditionDecision(412, "If-None-Match")


class TestParseEtag(unittest.TestCase):
    def test_strong_weak_and_empty(self) -> None:
        self.assertEqual(parse_etag('"abc"'), EntityTag("abc"))
        self.assertEqual(parse_etag('W/"abc"'), EntityTag("abc", weak=True))
        self.assertEqual(parse_etag('""'), EntityTag(""))
        self.assertEqual(parse_etag('"a,b\\\xff"'), EntityTag("a,b\\\xff"))

    def test_invalid_tags_raise(self) -> None:
        for bad in ("", "abc", '"abc', 'w/"abc"', 'W/ "abc"', ' "a"', '"a"\n', '"a b"',
                    '"a"b"', '"\x7f"', '"\u0100"', "*"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_etag(bad)


class TestParseEtagList(unittest.TestCase):
    def test_wildcard(self) -> None:
        self.assertIsNone(parse_etag_list("*"))
        self.assertIsNone(parse_etag_list(" \t* "))

    def test_list_with_whitespace_and_empty_elements(self) -> None:
        self.assertEqual(
            parse_etag_list(' , "a" ,\tW/"b",, "c,d" ,'),
            (EntityTag("a"), EntityTag("b", weak=True), EntityTag("c,d")),
        )

    def test_empty_values(self) -> None:
        for value in ("", "   ", " , ,"):
            with self.subTest(value=value):
                self.assertEqual(parse_etag_list(value), ())

    def test_invalid_lists_raise(self) -> None:
        for bad in ("abc", '"a" "b"', '"a";"b"', '*, "a"', '"a", *', "**", '"a", b',
                    '"a', '"a"\n', " " * 10000 + "x"):
            with self.subTest(bad=bad[:20]), self.assertRaises(ValueError):
                parse_etag_list(bad)


class TestIfMatch(unittest.TestCase):
    def test_strong_comparison(self) -> None:
        cases = [
            ('"v1"', '"v1"', PROCEED),
            ('"v1"', '"v0", "v1"', PROCEED),
            ('"v1"', '"v2"', IF_MATCH_FAILED),
            ('"v1"', '"V1"', IF_MATCH_FAILED),
            ('"v1"', 'W/"v1"', IF_MATCH_FAILED),
            ('W/"v1"', '"v1"', IF_MATCH_FAILED),
            ('W/"v1"', 'W/"v1"', IF_MATCH_FAILED),
            ('"v1"', "", IF_MATCH_FAILED),
        ]
        for current, header, expected in cases:
            with self.subTest(current=current, header=header):
                decision = evaluate_preconditions("PUT", current, if_match=header)
                self.assertEqual(decision, expected)

    def test_wildcard_requires_existing_representation(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match="*"), PROCEED)
        self.assertEqual(evaluate_preconditions("PUT", None, if_match="*"), IF_MATCH_FAILED)
        self.assertEqual(evaluate_preconditions("PUT", None, if_match='"v1"'), IF_MATCH_FAILED)

    def test_failure_is_412_even_for_get(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"', if_match='"v2"'), IF_MATCH_FAILED)


class TestIfNoneMatch(unittest.TestCase):
    def test_weak_comparison(self) -> None:
        for current in ('"v1"', 'W/"v1"'):
            for header in ('"v1"', 'W/"v1"', '"v0", W/"v1"', "*"):
                with self.subTest(current=current, header=header):
                    decision = evaluate_preconditions("GET", current, if_none_match=header)
                    self.assertEqual(decision, NOT_MODIFIED)

    def test_status_depends_on_method(self) -> None:
        expected = {
            "GET": NOT_MODIFIED,
            "HEAD": NOT_MODIFIED,
            "PUT": NONE_MATCH_FAILED,
            "POST": NONE_MATCH_FAILED,
            "PATCH": NONE_MATCH_FAILED,
            "DELETE": NONE_MATCH_FAILED,
            "get": NONE_MATCH_FAILED,
        }
        for method, decision in expected.items():
            with self.subTest(method=method):
                self.assertEqual(
                    evaluate_preconditions(method, '"v1"', if_none_match='"v1"'), decision
                )

    def test_no_match_proceeds(self) -> None:
        for header in ('"v2"', 'W/"v2", "v3"', ""):
            with self.subTest(header=header):
                self.assertEqual(
                    evaluate_preconditions("GET", '"v1"', if_none_match=header), PROCEED
                )

    def test_create_only_put(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_none_match="*"), PROCEED)
        self.assertEqual(
            evaluate_preconditions("PUT", '"v1"', if_none_match="*"), NONE_MATCH_FAILED
        )


class TestEvaluationOrder(unittest.TestCase):
    def test_no_headers_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"'), PROCEED)
        self.assertEqual(evaluate_preconditions("PUT", None), PROCEED)

    def test_if_match_takes_precedence(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_match='"v2"', if_none_match='"v1"')
        self.assertEqual(decision, IF_MATCH_FAILED)

    def test_if_none_match_applies_after_if_match_passes(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_match='"v1"', if_none_match='"v1"')
        self.assertEqual(decision, NOT_MODIFIED)

    def test_methods_that_ignore_preconditions(self) -> None:
        for method in ("CONNECT", "OPTIONS", "TRACE"):
            with self.subTest(method=method):
                decision = evaluate_preconditions(
                    method, '"v1"', if_match='"v2"', if_none_match="*"
                )
                self.assertEqual(decision, PROCEED)

    def test_malformed_input_raises_even_if_outcome_is_already_known(self) -> None:
        cases = [
            ("v1", {}),
            ('"v1"', {"if_match": "v1"}),
            ('"v1"', {"if_match": '"v2"', "if_none_match": "v1"}),
            (None, {"if_none_match": "v1"}),
        ]
        for current, headers in cases:
            with self.subTest(current=current, headers=headers), self.assertRaises(ValueError):
                evaluate_preconditions("PUT", current, **headers)

    def test_decision_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            evaluate_preconditions("GET", None).status = 412  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
