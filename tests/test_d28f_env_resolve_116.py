import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_env_resolve_116 import (
    DEFAULT_MAX_DEPTH,
    CycleError,
    MissingKey,
    MissingVariableError,
    TemplateError,
    TemplateSyntaxError,
    find_references,
    missing_keys,
    resolve_template,
)


class TestResolveHappyPaths(unittest.TestCase):
    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(resolve_template("hello world", []), "hello world")

    def test_simple_reference(self) -> None:
        self.assertEqual(resolve_template("${HOST}", [{"HOST": "example"}]), "example")

    def test_reference_inside_text(self) -> None:
        self.assertEqual(resolve_template("http://${HOST}:8080/x", [{"HOST": "h"}]), "http://h:8080/x")

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{}]), "8080")

    def test_default_used_when_value_empty(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{"PORT": ""}]), "8080")

    def test_defined_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_template("${PORT:-8080}", [{"PORT": "9000"}]), "9000")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("[${X:-}]", [{}]), "[]")

    def test_set_but_empty_without_default_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${X}]", [{"X": ""}]), "[]")

    def test_first_layer_takes_precedence(self) -> None:
        layers = [{"X": "override"}, {"X": "base"}]
        self.assertEqual(resolve_template("${X}", layers), "override")

    def test_empty_value_in_earlier_layer_shadows_later_layer(self) -> None:
        self.assertEqual(resolve_template("[${X}]", [{"X": ""}, {"X": "base"}]), "[]")

    def test_later_layer_used_when_earlier_lacks_key(self) -> None:
        self.assertEqual(resolve_template("${A}-${B}", [{"A": "1"}, {"B": "2"}]), "1-2")

    def test_layered_value_expands_recursively(self) -> None:
        layers = [{"URL": "${SCHEME}://${HOST}", "HOST": "${HOST_NAME:-localhost}"}, {"SCHEME": "https"}]
        self.assertEqual(resolve_template("${URL}", layers), "https://localhost")

    def test_default_can_reference_other_variable(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_nested_default_chain(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-${C:-last}}}", [{}]), "last")

    def test_escaped_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_template("$${HOME}", [{"HOME": "x"}]), "${HOME}")

    def test_double_dollar_is_literal_dollar(self) -> None:
        self.assertEqual(resolve_template("cost $$5", []), "cost $5")

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_template("$5 and $ alone $", []), "$5 and $ alone $")

    def test_empty_template_gives_empty_string(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_empty_layers_sequence_is_allowed(self) -> None:
        self.assertEqual(resolve_template("${A:-z}", ()), "z")

    def test_empty_mapping_in_layers_is_allowed(self) -> None:
        self.assertEqual(resolve_template("${A:-z}", [{}]), "z")

    def test_unicode_text_is_preserved(self) -> None:
        self.assertEqual(resolve_template("naïve ${W:-日本}", [{}]), "naïve 日本")

    def test_deterministic_across_calls(self) -> None:
        layers = [{"A": "${B}-${C:-c}"}, {"B": "b"}]
        self.assertEqual(resolve_template("${A}", layers), resolve_template("${A}", layers))

    def test_repeated_reference_is_memoized_consistently(self) -> None:
        self.assertEqual(resolve_template("${A}${A}${A}", [{"A": "${B:-x}", "B": ""}]), "xxx")

    def test_max_depth_accepts_exact_limit(self) -> None:
        # ${A} -> ${B} -> default text: two levels of reference nesting.
        self.assertEqual(resolve_template("${A}", [{"A": "${B:-ok}"}], max_depth=2), "ok")

    def test_max_depth_default_is_documented_value(self) -> None:
        self.assertEqual(DEFAULT_MAX_DEPTH, 32)


class TestResolveErrors(unittest.TestCase):
    def test_missing_variable_raises_with_name_and_path(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${NOPE}", [{}])
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.path, ("NOPE",))

    def test_missing_variable_path_through_layers(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A}", [{"A": "${B}"}])
        self.assertEqual(ctx.exception.path, ("A", "B"))

    def test_missing_variable_is_template_error(self) -> None:
        with self.assertRaises(TemplateError):
            resolve_template("${NOPE}", [])

    def test_direct_self_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.path, ("A", "A"))

    def test_indirect_cycle_reports_chain(self) -> None:
        layers = [{"A": "${B}", "B": "x${C}", "C": "${A}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.path, ("A", "B", "C", "A"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(CycleError):
            resolve_template("${A:-${A}}", [{}])

    def test_cycle_is_template_error(self) -> None:
        with self.assertRaises(TemplateError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_depth_limit_exceeded(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(10)}, {"V10": "end"}]
        with self.assertRaises(TemplateError) as ctx:
            resolve_template("${V0}", layers, max_depth=5)
        self.assertNotIsInstance(ctx.exception, CycleError)
        self.assertIn("max_depth=5", str(ctx.exception))

    def test_depth_limit_is_inclusive_boundary(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(4)}, {"V4": "end"}]
        self.assertEqual(resolve_template("${V0}", layers, max_depth=5), "end")
        with self.assertRaises(TemplateError):
            resolve_template("${V0}", layers, max_depth=4)


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${ABC", [])

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-abc", [])

    def test_empty_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [])

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [])

    def test_name_with_dash(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-B}", [])

    def test_unsupported_operator(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:+x}", [])

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", []), "a}b")

    def test_malformed_value_is_reported_with_variable_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A}", [{"A": "${oops"}])
        self.assertIn("'A'", str(ctx.exception))

    def test_malformed_value_not_reached_is_not_checked_at_resolution(self) -> None:
        # A value is only parsed when it is actually used; the layer itself is still validated.
        self.assertEqual(resolve_template("${A:-z}", [{"A": "", "B": "${oops"}]), "z")

    def test_syntax_error_is_template_error(self) -> None:
        with self.assertRaises(TemplateError):
            resolve_template("${", [])


class TestInputValidation(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(b"${A}", [])  # type: ignore[arg-type]

    def test_template_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(None, [])  # type: ignore[arg-type]

    def test_template_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template(["${A}"], [])  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "abc")  # type: ignore[arg-type]

    def test_layers_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layers_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", b"ab")  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [["A", "1"]])  # type: ignore[list-item]

    def test_layer_none_rejected_even_though_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{}, None])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{1: "x"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("plain", [{"BAD KEY": "x"}])

    def test_empty_layer_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("plain", [{"": "x"}])

    def test_layer_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{"A": 1}])  # type: ignore[dict-item]

    def test_layer_value_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{"A": ["x"]}])  # type: ignore[dict-item]

    def test_layer_value_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{"A": False}])  # type: ignore[dict-item]

    def test_max_depth_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [], max_depth=True)  # type: ignore[arg-type]

    def test_max_depth_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [], max_depth=2.0)  # type: ignore[arg-type]

    def test_max_depth_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("x", [], max_depth=0)

    def test_max_depth_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_template("x", [], max_depth=-1)

    def test_missing_keys_validates_inputs_too(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            missing_keys("${A}", [None])  # type: ignore[list-item]

    def test_find_references_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            find_references(123)  # type: ignore[arg-type]


class TestMissingKeys(unittest.TestCase):
    def test_no_missing_when_all_defined(self) -> None:
        self.assertEqual(missing_keys("${A}", [{"A": "1"}]), ())

    def test_no_missing_when_default_present(self) -> None:
        self.assertEqual(missing_keys("${A:-d}", [{}]), ())

    def test_empty_template_has_no_missing(self) -> None:
        self.assertEqual(missing_keys("", []), ())

    def test_reports_single_missing_key(self) -> None:
        self.assertEqual(missing_keys("${A}", []), (MissingKey("A", ("A",)),))

    def test_sorted_by_name(self) -> None:
        result = missing_keys("${Z} ${M} ${A}", [])
        self.assertEqual([item.name for item in result], ["A", "M", "Z"])

    def test_sorted_deterministically_by_path_for_same_name(self) -> None:
        layers = [{"X": "${Q}", "Y": "${Q}"}]
        result = missing_keys("${X}${Y}", layers)
        self.assertEqual(result, (MissingKey("Q", ("X", "Q")), MissingKey("Q", ("Y", "Q"))))

    def test_duplicate_reference_same_path_reported_once(self) -> None:
        self.assertEqual(missing_keys("${A}${A}", []), (MissingKey("A", ("A",)),))

    def test_missing_inside_default_is_reported(self) -> None:
        self.assertEqual(missing_keys("${A:-${B}}", []), (MissingKey("B", ("A", "B")),))

    def test_defined_outer_skips_missing_inside_unused_default(self) -> None:
        self.assertEqual(missing_keys("${A:-${B}}", [{"A": "x"}]), ())

    def test_missing_via_value_has_path(self) -> None:
        self.assertEqual(missing_keys("${A}", [{"A": "${B}-${C}"}]),
                         (MissingKey("B", ("A", "B")), MissingKey("C", ("A", "C"))))

    def test_shared_missing_reached_by_two_routes_both_reported(self) -> None:
        layers = [{"A": "${C}", "B": "${C}"}]
        result = missing_keys("${A}${B}", layers)
        self.assertEqual(result, (MissingKey("C", ("A", "C")), MissingKey("C", ("B", "C"))))

    def test_missing_keys_still_raise_on_cycle(self) -> None:
        with self.assertRaises(CycleError):
            missing_keys("${A}", [{"A": "${A}"}])

    def test_missing_keys_still_raise_on_syntax_error(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            missing_keys("${A", [])

    def test_missing_key_is_frozen(self) -> None:
        item = MissingKey("A", ("A",))
        with self.assertRaises(FrozenInstanceError):
            item.name = "B"  # type: ignore[misc]

    def test_missing_keys_returns_tuple(self) -> None:
        self.assertIsInstance(missing_keys("${A}", []), tuple)


class TestFindReferences(unittest.TestCase):
    def test_empty_template(self) -> None:
        self.assertEqual(find_references(""), ())

    def test_no_references(self) -> None:
        self.assertEqual(find_references("plain $$ text"), ())

    def test_sorted_and_unique(self) -> None:
        self.assertEqual(find_references("${B} ${A} ${B}"), ("A", "B"))

    def test_includes_names_in_defaults(self) -> None:
        self.assertEqual(find_references("${A:-${B:-${C}}}"), ("A", "B", "C"))

    def test_escaped_reference_not_counted(self) -> None:
        self.assertEqual(find_references("$${HIDDEN}"), ())

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            find_references("${A:-")


if __name__ == "__main__":
    unittest.main()
