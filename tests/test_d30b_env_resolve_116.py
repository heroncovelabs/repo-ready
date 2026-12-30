import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_116 import (
    CyclicReferenceError,
    EnvResolveError,
    MissingVariableError,
    Reference,
    TemplateSyntaxError,
    parse_template,
    resolve_env,
)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_layers_returns_empty_dict(self) -> None:
        self.assertEqual(resolve_env([]), {})

    def test_empty_layer_returns_empty_dict(self) -> None:
        self.assertEqual(resolve_env([{}]), {})

    def test_empty_tuple_layers_and_empty_environ(self) -> None:
        self.assertEqual(resolve_env((), {}), {})

    def test_empty_template_value_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]), {"A": ""})

    def test_empty_default_is_a_real_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B:-}"}]), {"A": ""})

    def test_environ_only_names_are_not_in_result(self) -> None:
        self.assertEqual(resolve_env([{"A": "x"}], {"Z": "1"}), {"A": "x"})

    def test_environ_empty_value_overrides_template(self) -> None:
        self.assertEqual(resolve_env([{"A": "x"}], {"A": ""}), {"A": ""})

    def test_literal_text_passes_through(self) -> None:
        self.assertEqual(resolve_env([{"A": "a $ b } c $x"}]), {"A": "a $ b } c $x"})

    def test_dollar_at_end_is_literal(self) -> None:
        self.assertEqual(resolve_env([{"A": "cost$"}]), {"A": "cost$"})

    def test_very_long_value_round_trips(self) -> None:
        text = "x" * 100_000
        self.assertEqual(resolve_env([{"A": text}]), {"A": text})

    def test_deep_chain_of_references(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}:-end}}" for i in range(50)}
        layer["V50"] = "done"
        result = resolve_env([layer])
        self.assertEqual(result["V0"], "done")
        self.assertEqual(len(result), 51)


class TestHappyPaths(unittest.TestCase):
    def test_plain_reference_from_environ(self) -> None:
        self.assertEqual(resolve_env([{"A": "${HOST}"}], {"HOST": "h"}), {"A": "h"})

    def test_default_used_when_missing(self) -> None:
        self.assertEqual(resolve_env([{"A": "${PORT:-8080}"}]), {"A": "8080"})

    def test_default_ignored_when_present(self) -> None:
        self.assertEqual(resolve_env([{"A": "${PORT:-8080}"}], {"PORT": "9"}), {"A": "9"})

    def test_environ_empty_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "${PORT:-8080}"}], {"PORT": ""}), {"A": ""})

    def test_reference_to_template_key(self) -> None:
        self.assertEqual(resolve_env([{"A": "x", "B": "${A}-y"}]), {"A": "x", "B": "x-y"})

    def test_chained_templates_resolve_transitively(self) -> None:
        self.assertEqual(
            resolve_env([{"A": "${B}/a", "B": "${C}/b", "C": "root"}]),
            {"A": "root/b/a", "B": "root/b", "C": "root"},
        )

    def test_later_layer_overrides_earlier(self) -> None:
        result = resolve_env([{"A": "base", "B": "${A}"}, {"A": "local"}])
        self.assertEqual(result, {"A": "local", "B": "local"})

    def test_layers_accept_any_mapping(self) -> None:
        layer = OrderedDict([("A", "1")])
        self.assertEqual(resolve_env((layer,)), {"A": "1"})

    def test_environ_overrides_template_key(self) -> None:
        self.assertEqual(resolve_env([{"A": "tpl"}], {"A": "env"}), {"A": "env"})

    def test_environ_value_is_not_expanded(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B}"}], {"B": "${C}"}), {"A": "${C}"})

    def test_default_with_nested_reference_uses_inner_value(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-${Y:-z}}"}], {"Y": "w"}), {"A": "w"})

    def test_default_with_nested_default_falls_through(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-${Y:-z}}"}]), {"A": "z"})

    def test_default_containing_literal_text(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-a-b.c/d}"}]), {"A": "a-b.c/d"})

    def test_adjacent_references(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-1}${Y:-2}"}]), {"A": "12"})

    def test_unused_default_with_undefined_name_is_not_an_error(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-${NOPE}}"}], {"X": "v"}), {"A": "v"})

    def test_result_is_sorted_by_key(self) -> None:
        result = resolve_env([{"zeta": "1", "alpha": "2", "Mid": "3"}])
        self.assertEqual(list(result), ["Mid", "alpha", "zeta"])

    def test_result_is_deterministic_across_input_order(self) -> None:
        a = resolve_env([{"B": "1", "A": "2"}])
        b = resolve_env([{"A": "2", "B": "1"}])
        self.assertEqual(a, b)
        self.assertEqual(list(a), list(b))

    def test_repeated_resolution_is_stable(self) -> None:
        layers = [{"A": "${B:-x}", "B": "${C:-y}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_input_is_not_mutated(self) -> None:
        layer = {"A": "${B:-x}"}
        environ = {"B": "v"}
        resolve_env([layer], environ)
        self.assertEqual(layer, {"A": "${B:-x}"})
        self.assertEqual(environ, {"B": "v"})

    def test_shared_reference_resolved_once_per_use(self) -> None:
        self.assertEqual(
            resolve_env([{"A": "${B}${B}", "B": "${C:-q}"}]),
            {"A": "qq", "B": "q"},
        )

    def test_unicode_values_round_trip(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-héllo ✓}"}]), {"A": "héllo ✓"})


class TestParseTemplate(unittest.TestCase):
    def test_plain_text_is_single_literal(self) -> None:
        self.assertEqual(parse_template("abc"), ("abc",))

    def test_empty_text_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_reference_without_default(self) -> None:
        self.assertEqual(parse_template("${A}"), (Reference("A", None),))

    def test_reference_with_empty_default(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Reference("A", ()),))

    def test_reference_with_literal_default(self) -> None:
        self.assertEqual(parse_template("x${A:-b}y"), ("x", Reference("A", ("b",)), "y"))

    def test_nested_default_is_structured(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B}}"),
            (Reference("A", (Reference("B", None),)),),
        )

    def test_stray_close_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("a}b"), ("a}b",))

    def test_dollar_without_brace_is_literal(self) -> None:
        self.assertEqual(parse_template("$A $"), ("$A $",))


class TestReferenceDataclass(unittest.TestCase):
    def test_equal_references_compare_equal(self) -> None:
        self.assertEqual(Reference("A", ("x",)), Reference("A", ("x",)))

    def test_reference_is_frozen(self) -> None:
        ref = Reference("A")
        with self.assertRaises(AttributeError):
            ref.name = "B"  # type: ignore[misc]

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Reference(1)  # type: ignore[arg-type]

    def test_list_name_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            Reference(["A"])  # type: ignore[arg-type]

    def test_invalid_name_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            Reference("1A")

    def test_name_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            Reference("A\n")

    def test_default_must_be_tuple_or_none(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", "x")  # type: ignore[arg-type]

    def test_default_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", ["x"])  # type: ignore[arg-type]

    def test_default_parts_must_be_str_or_reference(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", (1,))  # type: ignore[arg-type]


class TestCycleDetection(unittest.TestCase):
    def test_two_cycle_reports_path(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_env([{"A": "${B:-x}", "B": "${A:-y}"}])

    def test_cycle_reports_only_loop_members(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"TOP": "${A}", "A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_environ_breaks_cycle(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B}", "B": "${A}"}], {"A": "v"}), {"A": "v", "B": "v"})

    def test_unused_default_cycle_is_not_evaluated(self) -> None:
        self.assertEqual(resolve_env([{"A": "x", "B": "${A:-${B}}"}]), {"A": "x", "B": "x"})

    def test_cycle_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(CyclicReferenceError, EnvResolveError))


class TestMissingVariableDiagnostics(unittest.TestCase):
    def test_missing_without_default_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${NOPE}"}])
        self.assertEqual(ctx.exception.missing, (("NOPE", "A"),))

    def test_missing_names_are_sorted_and_unique(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"Z": "${B}${A}", "Y": "${A}"}])
        self.assertEqual(ctx.exception.missing, (("A", "Y"), ("A", "Z"), ("B", "Z")))

    def test_message_names_variable_and_owner(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"APP": "${DB_URL}"}])
        message = str(ctx.exception)
        self.assertIn("'DB_URL'", message)
        self.assertIn("'APP'", message)

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(ctx.exception.missing, (("Y", "A"),))

    def test_missing_in_default_not_reported_when_default_unused(self) -> None:
        self.assertEqual(resolve_env([{"A": "${X:-${Y}}"}], {"X": "1"}), {"A": "1"})

    def test_missing_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(MissingVariableError, EnvResolveError))

    def test_missing_error_does_not_echo_values(self) -> None:
        secret = "s3cr3t-" + "value"
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": secret + "${NOPE}"}])
        self.assertNotIn(secret, str(ctx.exception))


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax(self, template: str, position: int) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env([{"A": template}])
        self.assertEqual(ctx.exception.position, position)

    def test_unterminated_reference(self) -> None:
        self.assert_syntax("${A", 0)

    def test_unterminated_default(self) -> None:
        self.assert_syntax("x${A:-b", 1)

    def test_unterminated_nested_default(self) -> None:
        self.assert_syntax("${A:-${B:-c}", 0)

    def test_empty_name(self) -> None:
        self.assert_syntax("${}", 2)

    def test_name_starting_with_digit(self) -> None:
        self.assert_syntax("${1A}", 2)

    def test_bare_dollar_brace_at_end(self) -> None:
        self.assert_syntax("${", 2)

    def test_unsupported_operator(self) -> None:
        self.assert_syntax("${A-b}", 3)

    def test_unsupported_operator_colon_only(self) -> None:
        self.assert_syntax("${A:+b}", 3)

    def test_syntax_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(TemplateSyntaxError, EnvResolveError))

    def test_syntax_error_in_unused_template_still_raises(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env([{"A": "ok", "B": "${"}], {"A": "x"})

    def test_parse_template_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]

    def test_parse_template_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]


class TestInvalidInputErrors(unittest.TestCase):
    def test_layers_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_layers_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("ab")  # type: ignore[arg-type]

    def test_layers_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(b"ab")  # type: ignore[arg-type]

    def test_layers_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]

    def test_layers_integer_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(3)  # type: ignore[arg-type]

    def test_layer_that_is_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([["A", "1"]])  # type: ignore[list-item]

    def test_layer_that_is_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([None])  # type: ignore[list-item]

    def test_layer_that_is_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(["A=1"])  # type: ignore[list-item]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_list_key_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], {["A"]: "x"})  # type: ignore[dict-item]

    def test_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]

    def test_none_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": None}])  # type: ignore[dict-item]

    def test_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": ["${B}"]}])  # type: ignore[dict-item]

    def test_bool_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": True}])  # type: ignore[dict-item]

    def test_invalid_key_name_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"BAD-NAME": "x"}])

    def test_key_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A\n": "x"}])

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"": "x"}])

    def test_environ_non_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], ["A"])  # type: ignore[arg-type]

    def test_environ_list_of_pairs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], [("A", "1")])  # type: ignore[arg-type]

    def test_environ_non_str_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], {"B": 1})  # type: ignore[dict-item]

    def test_environ_invalid_name_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "x"}], {"NOT VALID": "1"})

    def test_environ_name_that_cannot_change_result_is_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], {"Z": None})  # type: ignore[dict-item]

    def test_unused_layer_record_is_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}, {"B": 2}])  # type: ignore[dict-item]

    def test_all_domain_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))
        with self.assertRaises(ValueError):
            resolve_env([{"A": "${"}])


if __name__ == "__main__":
    unittest.main()
