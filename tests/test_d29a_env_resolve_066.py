import unittest

from repo_ready.d29a_env_resolve_066 import (
    EnvCycleError,
    EnvReference,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    parse_template,
    resolve_env,
)


class ParseTemplateTests(unittest.TestCase):
    def test_empty_template_gives_no_segments(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("hello}world"), ("hello}world",))

    def test_bare_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("$5 and $"), ("$5 and $",))

    def test_simple_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}"), (EnvReference("HOST"),))

    def test_reference_with_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}"),
            (EnvReference("PORT", ("8080",)),),
        )

    def test_empty_default_is_empty_tuple(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (EnvReference("A", ()),))

    def test_nested_default_reference(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-x}}"),
            (EnvReference("A", (EnvReference("B", ("x",)),)),),
        )

    def test_literal_mixed_with_references(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST:-h}:${PORT}/"),
            ("http://", EnvReference("HOST", ("h",)), ":", EnvReference("PORT"), "/"),
        )

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_template(b"${A}")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_template(None)  # type: ignore[arg-type]

    def test_rejects_unclosed_reference(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A")

    def test_rejects_unclosed_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-b")

    def test_rejects_nested_unclosed_default(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A:-${B:-c}")

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${}")

    def test_rejects_name_starting_with_digit(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${1A}")

    def test_rejects_name_with_dash(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A-B}")

    def test_rejects_unsupported_operator(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${A-b}")

    def test_bare_open_brace_is_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            parse_template("${")


class EnvReferenceTests(unittest.TestCase):
    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            EnvReference(1)  # type: ignore[arg-type]

    def test_rejects_invalid_name(self) -> None:
        with self.assertRaises(EnvTemplateError):
            EnvReference("bad name")

    def test_rejects_default_that_is_not_tuple(self) -> None:
        with self.assertRaises(TypeError):
            EnvReference("A", "x")  # type: ignore[arg-type]

    def test_rejects_default_with_bad_segment(self) -> None:
        with self.assertRaises(TypeError):
            EnvReference("A", (1,))  # type: ignore[arg-type]


class ResolveHappyPathTests(unittest.TestCase):
    def test_empty_layers_give_empty_result(self) -> None:
        result = resolve_env([])
        self.assertEqual(result, EnvResolution({}, (), ()))
        self.assertTrue(result.ok)

    def test_empty_layer_in_sequence(self) -> None:
        self.assertEqual(resolve_env([{}]).values, {})

    def test_literal_value(self) -> None:
        self.assertEqual(resolve_env([{"A": "x"}]).values, {"A": "x"})

    def test_empty_literal_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_default_used_when_unset(self) -> None:
        result = resolve_env([{"A": "${B:-fallback}"}])
        self.assertEqual(result.values, {"A": "fallback"})
        self.assertTrue(result.ok)

    def test_environ_value_wins_over_default(self) -> None:
        result = resolve_env([{"A": "${B:-fallback}"}], {"B": "real"})
        self.assertEqual(result.values, {"A": "real"})

    def test_environ_value_is_not_expanded(self) -> None:
        result = resolve_env([{"A": "${B}"}], {"B": "${C}", "C": "no"})
        self.assertEqual(result.values, {"A": "${C}"})

    def test_empty_environ_value_uses_default(self) -> None:
        result = resolve_env([{"A": "${B:-fallback}"}], {"B": ""})
        self.assertEqual(result.values, {"A": "fallback"})

    def test_empty_environ_value_without_default_stays_empty(self) -> None:
        result = resolve_env([{"A": "[${B}]"}], {"B": ""})
        self.assertEqual(result.values, {"A": "[]"})

    def test_empty_layer_value_uses_default(self) -> None:
        result = resolve_env([{"B": "", "A": "${B:-fallback}"}])
        self.assertEqual(result.values, {"A": "fallback", "B": ""})

    def test_empty_layer_value_without_default_stays_empty(self) -> None:
        result = resolve_env([{"B": "", "A": "[${B}]"}])
        self.assertEqual(result.values, {"A": "[]", "B": ""})

    def test_empty_default_gives_empty_string(self) -> None:
        self.assertEqual(resolve_env([{"A": "x${B:-}y"}]).values, {"A": "xy"})

    def test_layer_reference_is_expanded_recursively(self) -> None:
        result = resolve_env([{"A": "${B}/x", "B": "${C}/y", "C": "z"}])
        self.assertEqual(result.values, {"A": "z/y/x", "B": "z/y", "C": "z"})

    def test_layer_reference_beats_environ(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "layer"}], {"B": "env"})
        self.assertEqual(result.values, {"A": "layer", "B": "layer"})

    def test_earlier_layer_wins_on_duplicate_name(self) -> None:
        result = resolve_env([{"A": "first"}, {"A": "second", "B": "b"}])
        self.assertEqual(result.values, {"A": "first", "B": "b"})

    def test_later_layer_supplies_names_missing_from_earlier(self) -> None:
        result = resolve_env([{"A": "${B}"}, {"B": "late"}])
        self.assertEqual(result.values, {"A": "late", "B": "late"})

    def test_nested_defaults(self) -> None:
        result = resolve_env([{"A": "${X:-${Y:-${Z:-deep}}}"}])
        self.assertEqual(result.values, {"A": "deep"})

    def test_nested_default_uses_environ(self) -> None:
        result = resolve_env([{"A": "${X:-${Y:-none}}"}], {"Y": "yes"})
        self.assertEqual(result.values, {"A": "yes"})

    def test_values_are_sorted_by_name(self) -> None:
        result = resolve_env([{"zeta": "1", "alpha": "2", "mid": "3"}])
        self.assertEqual(list(result.values), ["alpha", "mid", "zeta"])

    def test_environ_none_means_empty_environment(self) -> None:
        self.assertEqual(resolve_env([{"A": "x"}], None).values, {"A": "x"})

    def test_environ_extra_names_are_ignored_in_values(self) -> None:
        result = resolve_env([{"A": "x"}], {"OTHER": "y"})
        self.assertEqual(result.values, {"A": "x"})

    def test_sequence_of_layers_can_be_tuple(self) -> None:
        self.assertEqual(resolve_env(({"A": "x"},)).values, {"A": "x"})

    def test_literal_dollar_survives(self) -> None:
        self.assertEqual(resolve_env([{"A": "cost $5"}]).values, {"A": "cost $5"})


class ResolveDiagnosticsTests(unittest.TestCase):
    def test_missing_reference_is_reported(self) -> None:
        result = resolve_env([{"A": "${B}"}])
        self.assertEqual(result.values, {})
        self.assertEqual(result.missing, (MissingReference("B", "A"),))
        self.assertEqual(result.unresolved, ("A",))
        self.assertFalse(result.ok)

    def test_missing_reports_each_missing_name_once(self) -> None:
        result = resolve_env([{"A": "${B}${B}${C}"}])
        self.assertEqual(
            result.missing,
            (MissingReference("B", "A"), MissingReference("C", "A")),
        )

    def test_missing_reference_is_not_reported_when_default_given(self) -> None:
        result = resolve_env([{"A": "${B:-x}"}])
        self.assertEqual(result.missing, ())
        self.assertTrue(result.ok)

    def test_dependents_of_unresolved_key_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "${D}", "E": "fine"}])
        self.assertEqual(result.values, {"E": "fine"})
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.missing, (MissingReference("D", "C"),))

    def test_missing_inside_default_is_reported(self) -> None:
        result = resolve_env([{"A": "${B:-${C}}"}])
        self.assertEqual(result.missing, (MissingReference("C", "A"),))
        self.assertEqual(result.unresolved, ("A",))

    def test_missing_sorted_by_owner_then_name(self) -> None:
        result = resolve_env([{"Z": "${B}", "A": "${Y}${X}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("X", "A"),
                MissingReference("Y", "A"),
                MissingReference("B", "Z"),
            ),
        )
        self.assertEqual(result.unresolved, ("A", "Z"))

    def test_missing_result_is_deterministic(self) -> None:
        layers = [{"B": "${Q}", "A": "${P}${Q}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_missing_message_does_not_leak_values(self) -> None:
        result = resolve_env([{"A": "${B}"}], {"SECRET": "hunter2"})
        self.assertNotIn("hunter2", repr(result))


class ResolveCycleTests(unittest.TestCase):
    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_name_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_longer_cycle_path_starts_at_entry_point(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "x${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${B:-${A}}"}])

    def test_cycle_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${A}"}])

    def test_cycle_message_names_path(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertIn("A -> A", str(ctx.exception))

    def test_cycle_not_triggered_by_repeated_reference(self) -> None:
        result = resolve_env([{"A": "${C}${C}", "B": "${C}", "C": "c"}])
        self.assertEqual(result.values, {"A": "cc", "B": "c", "C": "c"})

    def test_environ_name_matching_layer_name_is_not_a_cycle(self) -> None:
        self.assertEqual(resolve_env([{"B": "${A}"}], {"A": "env"}).values, {"B": "env"})


class ResolveValidationTests(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"})  # type: ignore[arg-type]

    def test_layers_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("AB")  # type: ignore[arg-type]

    def test_layers_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(b"AB")  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([["A", "x"]])  # type: ignore[list-item]

    def test_layer_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{1: "x"}])  # type: ignore[dict-item]

    def test_layer_name_must_be_identifier(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"bad name": "x"}])

    def test_layer_name_must_not_be_empty(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"": "x"}])

    def test_layer_template_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": None}])  # type: ignore[dict-item]

    def test_layer_template_must_not_be_list(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": ["x"]}])  # type: ignore[dict-item]

    def test_invalid_record_in_later_layer_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}, {"B": 3}])  # type: ignore[dict-item]

    def test_malformed_template_in_unused_key_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "x", "B": "${"}])

    def test_malformed_template_in_later_layer_is_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "x"}, {"B": "${A:-"}])

    def test_environ_must_be_mapping_or_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], ["A=1"])  # type: ignore[arg-type]

    def test_environ_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {1: "x"})  # type: ignore[dict-item]

    def test_environ_key_must_be_identifier(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([], {"A=B": "x"})

    def test_environ_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {"A": 1})  # type: ignore[dict-item]

    def test_environ_value_bool_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {"A": True})  # type: ignore[dict-item]

    def test_environ_value_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([], {"A": None})  # type: ignore[dict-item]

    def test_environ_record_unused_by_layers_is_still_checked(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env([{"A": "x"}], {"UNUSED": 5})  # type: ignore[dict-item]

    def test_resolution_is_immutable(self) -> None:
        result = resolve_env([{"A": "x"}])
        with self.assertRaises(AttributeError):
            result.values = {}  # type: ignore[misc]


class ResolveBoundaryTests(unittest.TestCase):
    def test_long_chain_within_limits(self) -> None:
        layers = [{f"K{i}": f"${{K{i + 1}:-end}}" for i in range(50)}]
        result = resolve_env(layers)
        self.assertEqual(result.values["K0"], "end")
        self.assertEqual(len(result.values), 50)

    def test_very_deep_chain_raises_resolve_error(self) -> None:
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(5000)}]
        with self.assertRaises(EnvResolveError):
            resolve_env(layers)

    def test_single_character_name(self) -> None:
        self.assertEqual(resolve_env([{"_": "${x:-y}"}]).values, {"_": "y"})

    def test_very_long_literal(self) -> None:
        text = "a" * 100000
        self.assertEqual(resolve_env([{"A": text}]).values, {"A": text})

    def test_repeated_calls_do_not_share_state(self) -> None:
        resolve_env([{"A": "${B}"}])
        result = resolve_env([{"A": "${B:-ok}"}])
        self.assertEqual(result.values, {"A": "ok"})
        self.assertEqual(result.missing, ())


if __name__ == "__main__":
    unittest.main()
