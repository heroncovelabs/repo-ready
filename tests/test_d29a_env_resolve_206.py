import dataclasses
import unittest

from repo_ready.d29a_env_resolve_206 import (
    MAX_NESTING_DEPTH,
    CycleError,
    EnvResolveError,
    EnvTemplateError,
    MissingKeyError,
    MissingReference,
    Ref,
    ResolvedEnv,
    parse_template,
    resolve_env,
)


class ResolveEnvTestCase(unittest.TestCase):
    def values(self, *layers, strict: bool = True) -> dict[str, str]:
        return resolve_env(list(layers), strict=strict).as_dict()


class TestHappyPaths(ResolveEnvTestCase):
    def test_plain_literal_passes_through(self) -> None:
        self.assertEqual(self.values({"A": "hello world"}), {"A": "hello world"})

    def test_reference_to_defined_variable(self) -> None:
        self.assertEqual(
            self.values({"HOST": "example", "URL": "https://${HOST}/x"}),
            {"HOST": "example", "URL": "https://example/x"},
        )

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(self.values({"A": "${MISSING:-fallback}"}), {"A": "fallback"})

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(self.values({"B": "", "A": "${B:-fallback}"}), {"A": "fallback", "B": ""})

    def test_defined_value_wins_over_default(self) -> None:
        self.assertEqual(self.values({"B": "real", "A": "${B:-fallback}"})["A"], "real")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(self.values({"A": "x${MISSING:-}y"}), {"A": "xy"})

    def test_plain_reference_to_empty_value_is_empty_not_missing(self) -> None:
        result = resolve_env([{"B": "", "A": "[${B}]"}])
        self.assertEqual(result.as_dict(), {"A": "[]", "B": ""})
        self.assertEqual(result.missing, ())

    def test_later_layer_overrides_earlier(self) -> None:
        self.assertEqual(
            self.values({"A": "base", "B": "1"}, {"A": "override"}),
            {"A": "override", "B": "1"},
        )

    def test_layer_value_overrides_default_resolution(self) -> None:
        self.assertEqual(self.values({"A": "${B:-d}"}, {"B": "set"})["A"], "set")

    def test_nested_defaults_resolve_inner_reference(self) -> None:
        self.assertEqual(
            self.values({"C": "c-val", "A": "${X:-${Y:-${C}}}"})["A"],
            "c-val",
        )

    def test_default_containing_reference_to_defined_variable(self) -> None:
        self.assertEqual(
            self.values({"ROOT": "/srv", "A": "${OUT:-${ROOT}/out}"})["A"],
            "/srv/out",
        )

    def test_chain_of_references_resolves_in_dependency_order(self) -> None:
        self.assertEqual(
            self.values({"C": "${B}", "B": "${A}", "A": "root"}),
            {"A": "root", "B": "root", "C": "root"},
        )

    def test_reference_to_variable_whose_value_is_a_default(self) -> None:
        self.assertEqual(self.values({"B": "${Z:-zz}", "A": "<${B}>"}), {"A": "<zz>", "B": "zz"})

    def test_bare_dollar_and_stray_brace_are_literal(self) -> None:
        self.assertEqual(self.values({"A": "$HOME and } and $ and $1"}), {"A": "$HOME and } and $ and $1"})

    def test_reference_names_accept_underscores_and_digits(self) -> None:
        self.assertEqual(self.values({"_a1": "x", "B": "${_a1}-${_a1:-no}"}), {"_a1": "x", "B": "x-x"})

    def test_value_containing_reference_syntax_is_not_reexpanded(self) -> None:
        self.assertEqual(self.values({"A": "x", "B": "${A}"}), {"A": "x", "B": "x"})
        self.assertEqual(self.values({"A": "${B}", "B": "lit${C:-}"}), {"A": "lit", "B": "lit"})

    def test_result_is_resolved_env_with_no_missing(self) -> None:
        result = resolve_env([{"A": "1"}])
        self.assertIsInstance(result, ResolvedEnv)
        self.assertEqual(result.values, (("A", "1"),))
        self.assertEqual(result.missing, ())


class TestEmptyAndBoundaryInputs(ResolveEnvTestCase):
    def test_no_layers_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([]), ResolvedEnv(values=(), missing=()))

    def test_tuple_of_layers_is_accepted(self) -> None:
        self.assertEqual(resolve_env(({"A": "1"},)).as_dict(), {"A": "1"})

    def test_empty_layer_is_accepted(self) -> None:
        self.assertEqual(resolve_env([{}, {"A": "1"}, {}]).as_dict(), {"A": "1"})

    def test_empty_template_gives_empty_value(self) -> None:
        self.assertEqual(self.values({"A": ""}), {"A": ""})

    def test_empty_name_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"": "x"}])

    def test_single_character_name_is_accepted(self) -> None:
        self.assertEqual(self.values({"x": "1"}), {"x": "1"})

    def test_strict_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}], strict=None)  # type: ignore[arg-type]

    def test_deep_but_allowed_nesting(self) -> None:
        template = "x"
        for _ in range(MAX_NESTING_DEPTH):
            template = "${Q:-" + template + "}"
        self.assertEqual(self.values({"A": template}), {"A": "x"})

    def test_nesting_beyond_limit_is_rejected(self) -> None:
        template = "x"
        for _ in range(MAX_NESTING_DEPTH + 1):
            template = "${Q:-" + template + "}"
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": template}])

    def test_long_dependency_chain_resolves(self) -> None:
        layer = {"V0": "end"}
        for i in range(1, 1500):
            layer[f"V{i}"] = f"${{V{i - 1}}}"
        self.assertEqual(self.values(layer)["V1499"], "end")


class TestMissingKeys(ResolveEnvTestCase):
    def test_strict_missing_reference_raises(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "${NOPE}"}])
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "NOPE"),))

    def test_strict_is_default(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_env([{"A": "${NOPE}"}])

    def test_missing_error_lists_all_missing_sorted(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"B": "${Z}", "A": "${Y}${X}"}])
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("A", "X"), MissingReference("A", "Y"), MissingReference("B", "Z")),
        )

    def test_missing_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "${NOPE}"}])

    def test_missing_error_message_names_variables_only(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "secret-value-${NOPE}"}])
        self.assertIn("A -> NOPE", str(ctx.exception))
        self.assertNotIn("secret-value", str(ctx.exception))

    def test_non_strict_records_missing_and_expands_to_empty(self) -> None:
        result = resolve_env([{"A": "[${NOPE}]", "B": "${Q}"}], strict=False)
        self.assertEqual(result.as_dict(), {"A": "[]", "B": ""})
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"), MissingReference("B", "Q")))

    def test_missing_inside_unused_default_is_not_reported(self) -> None:
        self.assertEqual(self.values({"B": "set", "A": "${B:-${NOPE}}"}), {"A": "set", "B": "set"})

    def test_missing_inside_used_default_is_reported(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "${UNSET:-${NOPE}}"}])
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "NOPE"),))

    def test_default_suppresses_missing_for_plain_reference_elsewhere(self) -> None:
        result = resolve_env([{"A": "${NOPE:-ok}"}], strict=False)
        self.assertEqual(result.missing, ())

    def test_missing_reference_is_a_dataclass_with_fields(self) -> None:
        self.assertEqual([f.name for f in dataclasses.fields(MissingReference)], ["variable", "name"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            MissingReference("A", "B").name = "C"  # type: ignore[misc]


class TestCycles(ResolveEnvTestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_longer_cycle_reports_path_from_smallest_name(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"C": "${A}", "A": "${B}", "B": "${C}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_reached_from_acyclic_branch_is_reported(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"TOP": "${X}", "X": "${Y}", "Y": "${X}"}])
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_cycle_inside_unused_default_is_still_reported(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"B": "set", "A": "${B:-${A}}"}])

    def test_cycle_through_default_is_reported(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B:-x}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_is_not_masked_by_strict_false(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"A": "${B}", "B": "${A}"}], strict=False)

    def test_cycle_is_environment_error_subclass(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))

    def test_overridden_layer_breaks_cycle(self) -> None:
        self.assertEqual(self.values({"A": "${B}", "B": "${A}"}, {"B": "b"}), {"A": "b", "B": "b"})

    def test_cycle_error_message_names_variables(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(str(ctx.exception), "cyclic reference: A -> B -> A")


class TestMalformedTemplates(ResolveEnvTestCase):
    def assert_template_error(self, template: str) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": template}])

    def test_unterminated_reference(self) -> None:
        self.assert_template_error("${NAME")

    def test_bare_open_sequence(self) -> None:
        self.assert_template_error("${")

    def test_reference_without_name(self) -> None:
        self.assert_template_error("${}")

    def test_name_starting_with_digit(self) -> None:
        self.assert_template_error("${1ABC}")

    def test_name_with_invalid_character(self) -> None:
        self.assert_template_error("${A-B}")

    def test_single_colon_default_is_not_supported(self) -> None:
        self.assert_template_error("${A:B}")

    def test_unterminated_default(self) -> None:
        self.assert_template_error("${A:-x")

    def test_unterminated_nested_default(self) -> None:
        self.assert_template_error("${A:-${B:-x}")

    def test_error_message_names_variable_not_template(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"A": "password-hunter2${"}])
        self.assertIn("'A'", str(ctx.exception))
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_template_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvTemplateError, ValueError))


class TestParseTemplate(unittest.TestCase):
    def test_literal_only(self) -> None:
        self.assertEqual(parse_template("plain"), ("plain",))

    def test_empty_template_has_no_parts(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_reference(self) -> None:
        self.assertEqual(parse_template("a${B}c"), ("a", Ref("B"), "c"))

    def test_default_reference(self) -> None:
        self.assertEqual(parse_template("${B:-d}"), (Ref("B", ("d",)),))

    def test_empty_default_is_empty_tuple(self) -> None:
        self.assertEqual(parse_template("${B:-}"), (Ref("B", ()),))

    def test_nested_default_structure(self) -> None:
        self.assertEqual(parse_template("${A:-${B}}"), (Ref("A", (Ref("B"),)),))

    def test_non_str_template_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]

    def test_malformed_template_message_includes_variable_label(self) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            parse_template("${", "LABEL")
        self.assertIn("'LABEL'", str(ctx.exception))


class TestInvalidArguments(ResolveEnvTestCase):
    def test_layers_must_be_a_sequence_not_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]

    def test_layers_must_not_be_a_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]

    def test_layers_must_not_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("A=1")  # type: ignore[arg-type]

    def test_layers_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(b"A")  # type: ignore[arg-type]

    def test_layers_must_not_be_an_int(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(3)  # type: ignore[arg-type]

    def test_layer_must_be_a_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}, ["B", "2"]])  # type: ignore[list-item]

    def test_layer_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([None])  # type: ignore[list-item]

    def test_non_str_name_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_tuple_name_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{("A",): "x", "B": "y"}])  # type: ignore[dict-item]

    def test_non_str_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": 1}])  # type: ignore[dict-item]

    def test_none_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": None}])  # type: ignore[dict-item]

    def test_list_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": ["x"]}])  # type: ignore[dict-item]

    def test_invalid_name_with_dash_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"BAD-NAME": "x"}])

    def test_name_with_leading_digit_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"1A": "x"}])

    def test_name_with_newline_is_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A\n": "x"}])

    def test_strict_must_be_bool_not_truthy(self) -> None:
        for bad in (1, 0, "yes", None, []):
            with self.subTest(strict=bad):
                with self.assertRaises(TypeError):
                    resolve_env([{"A": "1"}], strict=bad)  # type: ignore[arg-type]

    def test_bool_name_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "1"}, {True: "x"}])  # type: ignore[dict-item]


class TestDeterminism(ResolveEnvTestCase):
    def test_values_sorted_by_name_regardless_of_insertion(self) -> None:
        result = resolve_env([{"C": "3", "A": "1", "B": "2"}])
        self.assertEqual(result.values, (("A", "1"), ("B", "2"), ("C", "3")))

    def test_repeated_calls_are_equal(self) -> None:
        layers = [{"A": "${B:-x}", "B": "${C}", "C": "c"}, {"D": "${A}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_missing_order_is_sorted(self) -> None:
        result = resolve_env([{"Z": "${Q}", "M": "${P}"}], strict=False)
        self.assertEqual(
            result.missing,
            (MissingReference("M", "P"), MissingReference("Z", "Q")),
        )

    def test_cycle_report_is_deterministic(self) -> None:
        for _ in range(3):
            with self.assertRaises(CycleError) as ctx:
                resolve_env([{"Y": "${X}", "X": "${Y}", "W": "${V}", "V": "${W}"}])
            self.assertEqual(ctx.exception.cycle, ("V", "W", "V"))

    def test_resolved_env_is_frozen(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
