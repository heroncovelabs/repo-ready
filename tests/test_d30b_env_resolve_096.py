import unittest

from repo_ready.d30b_env_resolve_096 import (
    MAX_CHAIN_DEPTH,
    MAX_NESTING_DEPTH,
    CycleError,
    EnvResolveError,
    Literal,
    MissingKeyError,
    Ref,
    TemplateSyntaxError,
    missing_keys,
    parse_template,
    resolve_env,
)


class TestHappyPath(unittest.TestCase):
    def test_plain_literal_is_unchanged(self) -> None:
        self.assertEqual(resolve_env({"A": "plain text"}), {"A": "plain text"})

    def test_reference_reads_environ(self) -> None:
        self.assertEqual(resolve_env({"A": "${HOST}"}, {"HOST": "h"}), {"A": "h"})

    def test_environ_value_is_not_expanded(self) -> None:
        self.assertEqual(resolve_env({"A": "${B}"}, {"B": "${C}", "C": "x"}), {"A": "${C}"})

    def test_fallback_used_when_unset(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}), {"A": "8080"})

    def test_fallback_ignored_when_set(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}, {"PORT": "9"}), {"A": "9"})

    def test_fallback_used_when_empty(self) -> None:
        self.assertEqual(resolve_env({"A": "${PORT:-8080}"}, {"PORT": ""}), {"A": "8080"})

    def test_empty_fallback_allowed(self) -> None:
        self.assertEqual(resolve_env({"A": "[${X:-}]"}), {"A": "[]"})

    def test_empty_value_kept_for_required_reference(self) -> None:
        self.assertEqual(resolve_env({"A": "[${X}]"}, {"X": ""}), {"A": "[]"})

    def test_nested_fallback(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-${Y:-z}}"}), {"A": "z"})

    def test_nested_fallback_uses_inner_value(self) -> None:
        self.assertEqual(resolve_env({"A": "${X:-${Y:-z}}"}, {"Y": "y"}), {"A": "y"})

    def test_template_layer_overrides_environ(self) -> None:
        self.assertEqual(resolve_env({"A": "t"}, {"A": "e"}), {"A": "t"})

    def test_templates_reference_each_other(self) -> None:
        result = resolve_env({"A": "${B}-a", "B": "b${C}", "C": "c"})
        self.assertEqual(result, {"A": "bc-a", "B": "bc", "C": "c"})

    def test_template_fallback_to_other_template(self) -> None:
        self.assertEqual(resolve_env({"A": "${B:-d}", "B": ""}), {"A": "d", "B": ""})

    def test_dollar_and_brace_without_name_are_literal(self) -> None:
        self.assertEqual(resolve_env({"A": "$5 } $ {x}"}), {"A": "$5 } $ {x}"})

    def test_result_is_sorted_by_name(self) -> None:
        result = resolve_env({"zeta": "1", "alpha": "2", "mid": "3"})
        self.assertEqual(list(result), ["alpha", "mid", "zeta"])

    def test_same_input_gives_same_output(self) -> None:
        templates = {"B": "${X:-1}", "A": "${B}${Y:-2}"}
        self.assertEqual(resolve_env(templates), resolve_env(dict(reversed(list(templates.items())))))

    def test_returns_new_dict_each_call(self) -> None:
        first = resolve_env({"A": "x"})
        first["A"] = "changed"
        self.assertEqual(resolve_env({"A": "x"}), {"A": "x"})


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_templates_give_empty_result(self) -> None:
        self.assertEqual(resolve_env({}), {})

    def test_environ_none_means_no_values(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, None), {"A": "x"})

    def test_empty_environ_mapping_accepted(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, {}), {"A": "x"})

    def test_empty_template_string(self) -> None:
        self.assertEqual(resolve_env({"A": ""}), {"A": ""})

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"": "x"})

    def test_name_with_leading_digit_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"1A": "x"})

    def test_name_with_newline_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A\n": "x"})

    def test_environ_name_with_newline_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "x"}, {"B\n": "v"})

    def test_invalid_environ_record_rejected_even_if_unused(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({}, {"bad-name": "v"})

    def test_missing_keys_empty_inputs(self) -> None:
        self.assertEqual(missing_keys({}), ())

    def test_missing_keys_none_environ(self) -> None:
        self.assertEqual(missing_keys({"A": "${X}"}, None), ("X",))

    def test_nesting_at_limit_is_accepted(self) -> None:
        text = "${X:-" * MAX_NESTING_DEPTH + "v" + "}" * MAX_NESTING_DEPTH
        self.assertEqual(resolve_env({"A": text}), {"A": "v"})

    def test_nesting_over_limit_is_rejected(self) -> None:
        text = "${X:-" * (MAX_NESTING_DEPTH + 1) + "v" + "}" * (MAX_NESTING_DEPTH + 1)
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": text})

    def test_chain_at_limit_is_accepted(self) -> None:
        templates = {f"T{i}": f"${{T{i + 1}}}" for i in range(MAX_CHAIN_DEPTH - 1)}
        templates[f"T{MAX_CHAIN_DEPTH - 1}"] = "end"
        self.assertEqual(resolve_env(templates)["T0"], "end")

    def test_chain_over_limit_is_rejected(self) -> None:
        templates = {f"T{i}": f"${{T{i + 1}}}" for i in range(MAX_CHAIN_DEPTH + 10)}
        templates[f"T{MAX_CHAIN_DEPTH + 10}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(templates)
        self.assertNotIsInstance(ctx.exception, CycleError)


class TestParseTemplate(unittest.TestCase):
    def test_parses_literal_and_required_ref(self) -> None:
        self.assertEqual(parse_template("a${X}"), (Literal("a"), Ref("X", None)))

    def test_parses_fallback_as_parts(self) -> None:
        self.assertEqual(
            parse_template("${X:-d}"),
            (Ref("X", (Literal("d"),)),),
        )

    def test_empty_string_parses_to_nothing(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${X}")  # type: ignore[arg-type]


class TestMissingKeyDiagnostics(unittest.TestCase):
    def test_missing_required_key_raises(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${DB_URL}"})
        self.assertEqual(ctx.exception.key, "DB_URL")
        self.assertEqual(ctx.exception.path, ("A",))

    def test_path_lists_reference_chain(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}", "C": "${NOPE}"})
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.path, ("A", "B", "C"))
        self.assertIn("A -> B -> C", str(ctx.exception))

    def test_first_missing_in_sorted_order_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"b": "${Y}", "a": "${X}"})
        self.assertEqual(ctx.exception.key, "X")

    def test_missing_keys_lists_all_sorted_unique(self) -> None:
        templates = {"A": "${Z}${Q}", "B": "${Q}${M:-ok}"}
        self.assertEqual(missing_keys(templates), ("Q", "Z"))

    def test_missing_keys_skips_unused_fallback(self) -> None:
        self.assertEqual(missing_keys({"A": "${X:-${HIDDEN}}"}, {"X": "v"}), ())

    def test_missing_keys_reports_used_fallback(self) -> None:
        self.assertEqual(missing_keys({"A": "${X:-${HIDDEN}}"}), ("HIDDEN",))

    def test_missing_keys_ok_when_all_set(self) -> None:
        self.assertEqual(missing_keys({"A": "${X}"}, {"X": "1"}), ())

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(MissingKeyError, ValueError))


class TestCycleDetection(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_with_fallback_is_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${A:-x}"})

    def test_two_node_cycle_reports_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_not_hidden_by_fallback(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${B:-x}", "B": "${A:-y}"})

    def test_cycle_detected_by_missing_keys(self) -> None:
        with self.assertRaises(CycleError):
            missing_keys({"A": "${B}", "B": "${A}"})

    def test_cycle_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env({"A": "${X"})
        self.assertEqual(ctx.exception.position, 3)

    def test_unterminated_fallback(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${X:-abc"})

    def test_empty_reference_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${}"})

    def test_reference_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${1X}"})

    def test_bad_operator(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${X-d}"})

    def test_hyphen_in_name_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "${A-B}"})

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TemplateSyntaxError, EnvResolveError))


class TestTypeValidation(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([("A", "x")])  # type: ignore[arg-type]

    def test_templates_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("A=x")  # type: ignore[arg-type]

    def test_environ_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({}, ["A"])  # type: ignore[arg-type]

    def test_environ_empty_list_is_wrong_type_not_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({}, [])  # type: ignore[arg-type]

    def test_environ_empty_string_is_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({}, "")  # type: ignore[arg-type]

    def test_template_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": 1})  # type: ignore[dict-item]

    def test_template_value_list_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": ["x"]})  # type: ignore[dict-item]

    def test_environ_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": None})  # type: ignore[dict-item]

    def test_environ_value_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {"B": b"v"})  # type: ignore[dict-item]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({1: "x"})  # type: ignore[dict-item]

    def test_non_str_environ_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({}, {("B",): "v"})  # type: ignore[dict-item]

    def test_non_str_key_rejected_by_missing_keys(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys({None: "x"})  # type: ignore[dict-item]

    def test_bool_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({True: "x"})  # type: ignore[dict-item]

    def test_missing_keys_wrong_environ_type(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys({"A": "x"}, 5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
