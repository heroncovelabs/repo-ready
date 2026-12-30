"""Unit tests for repo_ready.d30b_env_resolve_066 (variant d30b-066)."""

from __future__ import annotations

import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_066 import (
    MAX_NESTING_DEPTH,
    CyclicReferenceError,
    EnvResolveError,
    MissingVariableError,
    ResolvedEnv,
    TemplateSyntaxError,
    resolve_env,
    resolve_template,
)


def nested_template(depth: int) -> str:
    """Return a template whose default nesting is exactly ``depth`` levels deep."""
    return "${A:-" * depth + "x" + "}" * depth


class ResolveTemplateHappyPathTests(unittest.TestCase):
    def test_plain_text_without_references_is_returned_unchanged(self) -> None:
        self.assertEqual(resolve_template("hello world", []), "hello world")

    def test_defined_variable_is_substituted(self) -> None:
        self.assertEqual(resolve_template("${HOST}:8080", [{"HOST": "db"}]), "db:8080")

    def test_default_used_when_variable_undefined(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{}]), "8080")

    def test_default_ignored_when_variable_defined(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{"PORT": "9000"}]), "9000")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("[${OPT:-}]", []), "[]")

    def test_defined_empty_value_is_not_replaced_by_default(self) -> None:
        self.assertEqual(resolve_template("[${OPT:-fallback}]", [{"OPT": ""}]), "[]")

    def test_nested_default_references_another_variable(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "bee"}]), "bee")

    def test_nested_default_falls_through_to_literal(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{}]), "deep")

    def test_multiple_references_in_one_template(self) -> None:
        self.assertEqual(resolve_template("${A}-${B:-b}-${A}", [{"A": "a"}]), "a-b-a")

    def test_dollar_not_followed_by_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("$HOME $ $$x", []), "$HOME $ $$x")

    def test_default_containing_literal_text_and_dollar(self) -> None:
        self.assertEqual(resolve_template("${A:-cost $5}", []), "cost $5")

    def test_values_from_layers_are_expanded_recursively(self) -> None:
        self.assertEqual(resolve_template("${URL}", [{"URL": "${HOST}/api", "HOST": "h"}]), "h/api")

    def test_resolved_value_is_not_reparsed_for_braces(self) -> None:
        # The result of a substitution is literal text; braces it contains are kept.
        self.assertEqual(resolve_template("${A}", [{"A": "{x}"}]), "{x}")


class LayerPrecedenceTests(unittest.TestCase):
    def test_first_layer_wins(self) -> None:
        layers = [{"MODE": "override"}, {"MODE": "base"}]
        self.assertEqual(resolve_template("${MODE}", layers), "override")

    def test_later_layer_supplies_missing_name(self) -> None:
        layers = [{"A": "1"}, {"B": "2"}]
        self.assertEqual(resolve_template("${A}${B}", layers), "12")

    def test_empty_first_layer_does_not_shadow(self) -> None:
        self.assertEqual(resolve_template("${A}", [{}, {"A": "from-second"}]), "from-second")

    def test_mapping_subclass_is_accepted(self) -> None:
        layer = OrderedDict([("A", "ordered")])
        self.assertEqual(resolve_template("${A}", [layer]), "ordered")

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")


class ResolveEnvHappyPathTests(unittest.TestCase):
    def test_all_names_resolved_sorted(self) -> None:
        result = resolve_env([{"ZED": "z", "ALPHA": "a"}, {"MID": "m"}])
        self.assertEqual(result.values, (("ALPHA", "a"), ("MID", "m"), ("ZED", "z")))

    def test_selected_names_only(self) -> None:
        result = resolve_env([{"A": "1", "B": "2", "C": "3"}], ["C", "A"])
        self.assertEqual(result.values, (("A", "1"), ("C", "3")))

    def test_defaults_are_expanded_for_selected_names(self) -> None:
        result = resolve_env([{"URL": "${SCHEME:-https}://${HOST}"}, {"HOST": "x"}], ["URL"])
        self.assertEqual(result.as_dict(), {"URL": "https://x"})

    def test_as_dict_and_get(self) -> None:
        result = resolve_env([{"A": "1", "B": "2"}])
        self.assertEqual(result.as_dict(), {"A": "1", "B": "2"})
        self.assertEqual(result.get("B"), "2")

    def test_get_unknown_name_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            resolve_env([{"A": "1"}]).get("NOPE")

    def test_result_is_deterministic_regardless_of_insertion_order(self) -> None:
        first = resolve_env([{"B": "2", "A": "1"}])
        second = resolve_env([{"A": "1", "B": "2"}])
        self.assertEqual(first, second)


class EmptyAndBoundaryInputTests(unittest.TestCase):
    def test_no_layers_and_no_names_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([]).values, ())

    def test_empty_names_list_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([{"A": "1"}], []).values, ())

    def test_empty_layer_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([{}]).values, ())

    def test_empty_template_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_empty_template_value_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, (("A", ""),))

    def test_single_character_name_is_valid(self) -> None:
        self.assertEqual(resolve_template("${x}", [{"x": "1"}]), "1")

    def test_underscore_leading_name_is_valid(self) -> None:
        self.assertEqual(resolve_template("${_A1}", [{"_A1": "ok"}]), "ok")

    def test_nesting_at_maximum_depth_is_accepted(self) -> None:
        self.assertEqual(resolve_template(nested_template(MAX_NESTING_DEPTH), []), "x")

    def test_nesting_beyond_maximum_depth_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template(nested_template(MAX_NESTING_DEPTH + 1), [])

    def test_resolved_env_empty_values_is_valid(self) -> None:
        self.assertEqual(ResolvedEnv(()).as_dict(), {})


class MalformedTemplateTests(unittest.TestCase):
    def test_unterminated_reference_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("abc ${A", [{}])
        self.assertEqual(ctx.exception.position, 4)
        self.assertIn("unterminated", str(ctx.exception))

    def test_unterminated_default_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-b", [{}])

    def test_unterminated_nested_default_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-${B:-c}", [{}])

    def test_empty_reference_name_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [{}])

    def test_name_starting_with_digit_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [{}])

    def test_name_with_dash_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-B}", [{}])

    def test_single_colon_default_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:b}", [{}])

    def test_stray_closing_brace_at_top_level_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", []), "a}b")

    def test_syntax_error_in_unused_layer_value_is_still_reported(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env([{"A": "1", "BAD": "${oops"}], ["A"])

    def test_syntax_error_in_template_argument_is_reported(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A", [{}])

    def test_template_syntax_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(TemplateSyntaxError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


class MissingVariableTests(unittest.TestCase):
    def test_missing_variable_without_default_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${TOKEN}", [{}])
        self.assertEqual(ctx.exception.name, "TOKEN")
        self.assertEqual(ctx.exception.path, ())

    def test_missing_variable_diagnostic_includes_path(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"URL": "${HOST}/x", "PATHX": "${URL}"}])
        self.assertEqual(ctx.exception.name, "HOST")
        self.assertEqual(ctx.exception.path, ("PATHX", "URL"))
        self.assertIn("PATHX -> URL", str(ctx.exception))

    def test_requested_name_missing_from_all_layers_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "1"}], ["A", "B"])
        self.assertEqual(ctx.exception.name, "B")

    def test_missing_variable_inside_default_is_reported_when_default_used(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.name, "B")

    def test_unused_missing_default_reference_is_not_an_error(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"A": "set"}]), "set")

    def test_missing_variable_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(MissingVariableError, EnvResolveError))


class CyclicReferenceTests(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_step_cycle_reports_chain(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_three_step_cycle_reports_chain(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_template("${A}", [{"A": "x${B}", "B": "${C}", "C": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_template("${A}", [{"A": "${B:-${A}}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_default_referencing_self_while_undefined_is_missing_not_cycle(self) -> None:
        with self.assertRaises(MissingVariableError):
            resolve_template("${A:-${A}}", [{}])

    def test_self_reference_with_default_is_still_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_env([{"A": "${A:-fallback}"}])

    def test_cycle_only_reached_through_reference_is_detected(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_template("${TOP}", [{"TOP": "${LOOP}", "LOOP": "${LOOP}"}])

    def test_repeated_non_cyclic_reference_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve_template("${A}${A}", [{"A": "${B}", "B": "b"}]), "bb")

    def test_diamond_reference_is_not_a_cycle(self) -> None:
        layers = [{"TOP": "${L}${R}", "L": "${BASE}", "R": "${BASE}", "BASE": "z"}]
        self.assertEqual(resolve_template("${TOP}", layers), "zz")

    def test_cyclic_reference_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(CyclicReferenceError, EnvResolveError))


class WrongArgumentTypeTests(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [])  # type: ignore[arg-type]

    def test_layers_must_be_list_or_tuple(self) -> None:
        for bad in ({"A": "1"}, None, "A=1", {"A"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in ([("A", "1")], "A=1", None, 3, ["A"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_layer_key_tuple_is_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{("A", "B"): "x"}])  # type: ignore[dict-item]

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, True, ["x"], {"k": "v"}, b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{"A": bad}])  # type: ignore[dict-item]

    def test_huge_integer_value_is_type_error_not_overflow(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 10**400}])  # type: ignore[dict-item]

    def test_names_must_be_list_or_tuple(self) -> None:
        for bad in ("A", {"A"}, {"A": 1}, 0, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{"A": "1"}], bad)  # type: ignore[arg-type]

    def test_name_entries_must_be_str(self) -> None:
        for bad in (1, None, ["A"], b"A"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{"A": "1"}], [bad])  # type: ignore[list-item]


class MalformedRecordValueTests(unittest.TestCase):
    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"": "x"}])

    def test_invalid_key_characters_are_rejected(self) -> None:
        for bad in ("A-B", "1A", "A B", "A.B", "${A}"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_env([{bad: "x"}])

    def test_trailing_newline_in_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A\n": "x"}])

    def test_trailing_newline_in_requested_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1"}], ["A\n"])

    def test_non_ascii_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"\u00c4": "x"}])

    def test_empty_requested_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1"}], [""])

    def test_duplicate_requested_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1"}], ["A", "A"])

    def test_invalid_name_in_unselected_record_is_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "1", "BAD-KEY": "2"}], ["A"])

    def test_invalid_name_in_later_layer_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("${A}", [{"A": "1"}, {"9": "x"}])


class ResolvedEnvValidationTests(unittest.TestCase):
    def test_values_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv([("A", "1")])  # type: ignore[arg-type]

    def test_entries_must_be_pairs(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A",),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ResolvedEnv((["A", "1"],))  # type: ignore[arg-type]

    def test_entry_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", 1),))  # type: ignore[arg-type]

    def test_entry_name_must_be_valid(self) -> None:
        with self.assertRaises(ValueError):
            ResolvedEnv((("1A", "x"),))

    def test_entries_must_be_sorted_and_unique(self) -> None:
        with self.assertRaises(ValueError):
            ResolvedEnv((("B", "2"), ("A", "1")))
        with self.assertRaises(ValueError):
            ResolvedEnv((("A", "1"), ("A", "2")))


if __name__ == "__main__":
    unittest.main()
