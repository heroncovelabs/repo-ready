import unittest

from repo_ready.etag_conditional_evaluator_m23p1 import (
    ETag,
    PreconditionDecision,
    evaluate_preconditions,
    parse_entity_tag,
    parse_precondition_header,
)

PROCEED = PreconditionDecision(200, "proceed")
IF_MATCH_FAILED = PreconditionDecision(412, "if-match-failed")
NONE_MATCHED_304 = PreconditionDecision(304, "if-none-match-matched")
NONE_MATCHED_412 = PreconditionDecision(412, "if-none-match-matched")


class TestParseEntityTag(unittest.TestCase):
    def test_strong_and_weak_tags(self) -> None:
        self.assertEqual(parse_entity_tag('"abc"'), ETag(opaque="abc", weak=False))
        self.assertEqual(parse_entity_tag('W/"abc"'), ETag(opaque="abc", weak=True))

    def test_empty_opaque_tag_is_valid(self) -> None:
        self.assertEqual(parse_entity_tag('""'), ETag(opaque="", weak=False))

    def test_malformed_tags_raise(self) -> None:
        for bad in ("abc", '"abc', 'abc"', '"a"b"', 'W"a"', 'w/"a"', '"a" ', ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_entity_tag(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_entity_tag(None)  # type: ignore[arg-type]


class TestParsePreconditionHeader(unittest.TestCase):
    def test_wildcard(self) -> None:
        self.assertEqual(parse_precondition_header("*"), "*")
        self.assertEqual(parse_precondition_header("  * "), "*")

    def test_list_in_order_with_whitespace(self) -> None:
        self.assertEqual(
            parse_precondition_header('"a" ,  W/"b",""'),
            (ETag("a"), ETag("b", weak=True), ETag("")),
        )

    def test_empty_header_raises(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_precondition_header(bad)

    def test_malformed_list_raises(self) -> None:
        for bad in ('"a",', ',"a"', '"a" "b"', '*, "a"', "abc", '"a", b'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_precondition_header(bad)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_precondition_header(5)  # type: ignore[arg-type]


class TestEvaluatePreconditions(unittest.TestCase):
    def test_no_headers_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"'), PROCEED)
        self.assertEqual(evaluate_preconditions("PUT", None), PROCEED)

    def test_if_match_exact_strong_match_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match='"v1"'), PROCEED)

    def test_if_match_mismatch_is_412(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match='"v2"'), IF_MATCH_FAILED)

    def test_if_match_weak_tag_never_strongly_matches(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match='W/"v1"'), IF_MATCH_FAILED)
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match='"v1"'), IF_MATCH_FAILED)
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match='W/"v1"'), IF_MATCH_FAILED)

    def test_if_match_list_any_strong_match(self) -> None:
        self.assertEqual(
            evaluate_preconditions("PATCH", '"v2"', if_match='"v1", "v2", "v3"'), PROCEED
        )
        self.assertEqual(
            evaluate_preconditions("PATCH", '"v4"', if_match='"v1", "v2"'), IF_MATCH_FAILED
        )

    def test_if_match_wildcard(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match="*"), PROCEED)
        self.assertEqual(evaluate_preconditions("PUT", None, if_match="*"), IF_MATCH_FAILED)

    def test_if_match_on_missing_resource_fails(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_match='"v1"'), IF_MATCH_FAILED)

    def test_if_none_match_get_match_is_304(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_none_match='"v1"'), NONE_MATCHED_304
        )
        self.assertEqual(
            evaluate_preconditions("HEAD", '"v1"', if_none_match='"v1"'), NONE_MATCHED_304
        )

    def test_if_none_match_unsafe_match_is_412(self) -> None:
        self.assertEqual(
            evaluate_preconditions("PUT", '"v1"', if_none_match='"v1"'), NONE_MATCHED_412
        )
        self.assertEqual(
            evaluate_preconditions("DELETE", '"v1"', if_none_match="*"), NONE_MATCHED_412
        )

    def test_if_none_match_mismatch_proceeds(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_none_match='"v0", "v9"'), PROCEED
        )
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_none_match='"v0"'), PROCEED)

    def test_if_none_match_uses_weak_comparison(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", 'W/"v1"', if_none_match='"v1"'), NONE_MATCHED_304
        )
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_none_match='W/"v1"'), NONE_MATCHED_304
        )
        self.assertEqual(
            evaluate_preconditions("POST", 'W/"v1"', if_none_match='W/"v1"'), NONE_MATCHED_412
        )

    def test_if_none_match_wildcard_on_existing_resource(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_none_match="*"), NONE_MATCHED_304
        )

    def test_if_none_match_on_missing_resource_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_none_match="*"), PROCEED)
        self.assertEqual(evaluate_preconditions("GET", None, if_none_match='"v1"'), PROCEED)

    def test_if_match_failure_takes_precedence_over_if_none_match(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_match='"x"', if_none_match='"v1"'),
            IF_MATCH_FAILED,
        )

    def test_if_match_pass_then_if_none_match_applies(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_match='"v1"', if_none_match='"v1"'),
            NONE_MATCHED_304,
        )
        self.assertEqual(
            evaluate_preconditions("PUT", '"v1"', if_match='"v1"', if_none_match='"v1"'),
            NONE_MATCHED_412,
        )

    def test_method_is_case_insensitive(self) -> None:
        self.assertEqual(
            evaluate_preconditions("get", '"v1"', if_none_match='"v1"'), NONE_MATCHED_304
        )

    def test_invalid_method_raises(self) -> None:
        for bad in ("", "GE T", "GET1", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate_preconditions(bad, '"v1"')  # type: ignore[arg-type]

    def test_invalid_current_etag_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", "v1")

    def test_invalid_headers_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_preconditions("PUT", '"v1"', if_match="")
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", '"v1"', if_none_match="v1")

    def test_decision_is_frozen_value(self) -> None:
        self.assertEqual(PreconditionDecision(304, "x"), PreconditionDecision(304, "x"))


if __name__ == "__main__":
    unittest.main()
