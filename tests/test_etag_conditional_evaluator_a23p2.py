import unittest

from repo_ready.etag_conditional_evaluator_a23p2 import (
    EntityTag,
    PreconditionDecision,
    evaluate_preconditions,
    parse_entity_tag,
    parse_etag_list,
    strong_match,
    weak_match,
)


class TestParseEntityTag(unittest.TestCase):
    def test_strong_tag(self) -> None:
        self.assertEqual(parse_entity_tag('"abc"'), EntityTag("abc", weak=False))

    def test_weak_tag(self) -> None:
        self.assertEqual(parse_entity_tag('W/"abc"'), EntityTag("abc", weak=True))

    def test_empty_opaque_value(self) -> None:
        self.assertEqual(parse_entity_tag('""'), EntityTag(""))

    def test_comma_is_a_legal_etag_character(self) -> None:
        self.assertEqual(parse_entity_tag('"a,b"'), EntityTag("a,b"))

    def test_str_round_trips(self) -> None:
        for raw in ('"abc"', 'W/"abc"', '""'):
            self.assertEqual(str(parse_entity_tag(raw)), raw)

    def test_invalid_tags_raise_value_error(self) -> None:
        for raw in ("abc", '"abc', 'abc"', 'w/"abc"', 'W/abc', '"a"b"', '"a b"', " \"a\"", "", "*"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_entity_tag(raw)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_entity_tag(b'"abc"')  # type: ignore[arg-type]


class TestParseEtagList(unittest.TestCase):
    def test_wildcard_returns_none(self) -> None:
        self.assertIsNone(parse_etag_list("*"))
        self.assertIsNone(parse_etag_list(" \t* "))

    def test_single_tag(self) -> None:
        self.assertEqual(parse_etag_list('"a"'), (EntityTag("a"),))

    def test_multiple_tags_keep_order(self) -> None:
        self.assertEqual(
            parse_etag_list('"a", W/"b",\t"c"'),
            (EntityTag("a"), EntityTag("b", weak=True), EntityTag("c")),
        )

    def test_empty_elements_are_tolerated(self) -> None:
        self.assertEqual(
            parse_etag_list(' , "a",, "b" ,'), (EntityTag("a"), EntityTag("b"))
        )

    def test_comma_inside_tag_does_not_split(self) -> None:
        self.assertEqual(parse_etag_list('"a,b", "c"'), (EntityTag("a,b"), EntityTag("c")))

    def test_invalid_lists_raise_value_error(self) -> None:
        for raw in ("", "   ", ",", " , ,", "abc", '"a" "b"', '"a", *', '*, "a"', '"a",b', '"a'):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_etag_list(raw)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_etag_list(["\"a\""])  # type: ignore[arg-type]


class TestComparison(unittest.TestCase):
    def test_strong_comparison(self) -> None:
        self.assertTrue(strong_match(EntityTag("1"), EntityTag("1")))
        self.assertFalse(strong_match(EntityTag("1", weak=True), EntityTag("1")))
        self.assertFalse(strong_match(EntityTag("1"), EntityTag("1", weak=True)))
        self.assertFalse(strong_match(EntityTag("1", weak=True), EntityTag("1", weak=True)))
        self.assertFalse(strong_match(EntityTag("1"), EntityTag("2")))

    def test_weak_comparison(self) -> None:
        self.assertTrue(weak_match(EntityTag("1"), EntityTag("1")))
        self.assertTrue(weak_match(EntityTag("1", weak=True), EntityTag("1")))
        self.assertTrue(weak_match(EntityTag("1", weak=True), EntityTag("1", weak=True)))
        self.assertFalse(weak_match(EntityTag("1"), EntityTag("2")))


class TestEvaluateIfMatch(unittest.TestCase):
    def test_no_preconditions_proceed(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"')
        self.assertEqual(decision, PreconditionDecision(200, "all preconditions passed"))
        self.assertTrue(decision.proceed)

    def test_matching_strong_tag_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match='"v1"').status, 200)

    def test_any_tag_in_list_matches(self) -> None:
        self.assertEqual(
            evaluate_preconditions("PUT", '"v2"', if_match='"v1", "v2"').status, 200
        )

    def test_mismatch_fails(self) -> None:
        decision = evaluate_preconditions("PUT", '"v2"', if_match='"v1"')
        self.assertEqual(decision.status, 412)
        self.assertFalse(decision.proceed)

    def test_mismatch_fails_even_for_get(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v2"', if_match='"v1"').status, 412)

    def test_weak_tags_never_match_strongly(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_match='W/"v1"').status, 412)
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match='"v1"').status, 412)
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match='W/"v1"').status, 412)

    def test_wildcard_matches_existing_resource(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", 'W/"v1"', if_match="*").status, 200)

    def test_wildcard_fails_for_missing_resource(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_match="*").status, 412)

    def test_list_fails_for_missing_resource(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_match='"v1"').status, 412)

    def test_comparison_is_case_sensitive(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", '"ABC"', if_match='"abc"').status, 412)


class TestEvaluateIfNoneMatch(unittest.TestCase):
    def test_match_on_get_is_not_modified(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_none_match='"v1"')
        self.assertEqual(
            decision,
            PreconditionDecision(304, "If-None-Match matched the current entity tag"),
        )
        self.assertFalse(decision.proceed)

    def test_match_on_head_is_not_modified(self) -> None:
        self.assertEqual(evaluate_preconditions("HEAD", '"v1"', if_none_match='"v1"').status, 304)

    def test_match_on_unsafe_method_fails(self) -> None:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            with self.subTest(method=method):
                self.assertEqual(
                    evaluate_preconditions(method, '"v1"', if_none_match='"v1"').status, 412
                )

    def test_method_names_are_case_sensitive(self) -> None:
        self.assertEqual(evaluate_preconditions("get", '"v1"', if_none_match='"v1"').status, 412)

    def test_weak_comparison_is_used(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"', if_none_match='W/"v1"').status, 304)
        self.assertEqual(evaluate_preconditions("GET", 'W/"v1"', if_none_match='"v1"').status, 304)

    def test_no_match_proceeds(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v3"', if_none_match='"v1", W/"v2"').status, 200
        )

    def test_wildcard_with_existing_resource(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", '"v1"', if_none_match="*").status, 304)
        self.assertEqual(evaluate_preconditions("PUT", '"v1"', if_none_match="*").status, 412)

    def test_wildcard_with_missing_resource_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("PUT", None, if_none_match="*").status, 200)

    def test_list_with_missing_resource_proceeds(self) -> None:
        self.assertEqual(evaluate_preconditions("GET", None, if_none_match='"v1"').status, 200)


class TestEvaluateCombined(unittest.TestCase):
    def test_if_match_failure_takes_precedence(self) -> None:
        decision = evaluate_preconditions("GET", '"v1"', if_match='"v2"', if_none_match='"v1"')
        self.assertEqual(
            decision,
            PreconditionDecision(412, "If-Match did not match the current entity tag"),
        )

    def test_if_none_match_evaluated_after_if_match_passes(self) -> None:
        self.assertEqual(
            evaluate_preconditions("GET", '"v1"', if_match='"v1"', if_none_match='"v1"').status,
            304,
        )

    def test_both_pass(self) -> None:
        self.assertEqual(
            evaluate_preconditions("PUT", '"v1"', if_match="*", if_none_match='"v0"').status,
            200,
        )

    def test_deterministic(self) -> None:
        args = ("GET", '"v1"', '"v1", "v2"', 'W/"v1"')
        self.assertEqual(evaluate_preconditions(*args), evaluate_preconditions(*args))


class TestEvaluateInvalidInput(unittest.TestCase):
    def test_invalid_method(self) -> None:
        for method in ("", "GE T", "GET\n", "G(ET)"):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    evaluate_preconditions(method, '"v1"')

    def test_non_string_method(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_preconditions(None, '"v1"')  # type: ignore[arg-type]

    def test_invalid_current_etag(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", "v1")

    def test_non_string_current_etag(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_preconditions("GET", 1)  # type: ignore[arg-type]

    def test_malformed_headers_raise_even_when_unused(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", '"v1"', if_match='"v2"', if_none_match="bogus")
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", '"v1"', if_match="bogus")

    def test_empty_header_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_preconditions("GET", '"v1"', if_none_match="")

    def test_non_string_header_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_preconditions("GET", '"v1"', if_match=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
