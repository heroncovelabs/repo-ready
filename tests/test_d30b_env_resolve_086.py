import dataclasses
import unittest

from repo_ready.d30b_env_resolve_086 import (
    MAX_DEPTH,
    EnvCycleError,
    EnvMissingError,
    EnvSyntaxError,
    EnvTemplateError,
    MissingKey,
    ResolvedEnv,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_text_passes_through(self) -> None:
        result = resolve_env({"A": "hello world"})
        self.assertEqual(result.values, (("A", "hello world"),))
        self.assertEqual(result.missing, ())

    def test_environ_reference(self) -> None:
        result = resolve_env({"A": "x=${HOST}"}, {"HOST": "example"})
        self.assertEqual(result.as_dict(), {"A": "x=example"})

    def test_default_used_when_unset(self) -> None:
        result = resolve_env({"A": "${PORT:-8080}"}, {})
        self.assertEqual(result.as_dict(), {"A": "8080"})
        self.assertEqual(result.missing, ())

    def test_environ_wins_over_default(self) -> None:
        result = resolve_env({"A": "${PORT:-8080}"}, {"PORT": "9000"})
        self.assertEqual(result.as_dict(), {"A": "9000"})

    def test_empty_environ_value_falls_back_to_default(self) -> None:
        result = resolve_env({"A": "${PORT:-8080}"}, {"PORT": ""})
        self.assertEqual(result.as_dict(), {"A": "8080"})

    def test_empty_default_is_allowed(self) -> None:
        result = resolve_env({"A": "[${X:-}]"}, {})
        self.assertEqual(result.as_dict(), {"A": "[]"})

    def test_template_layer_overrides_environ(self) -> None:
        result = resolve_env({"BASE": "root", "A": "${BASE}/x"}, {"BASE": "env"})
        self.assertEqual(result.as_dict(), {"A": "root/x", "BASE": "root"})

    def test_layers_chain_across_several_templates(self) -> None:
        result = resolve_env({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(result.as_dict(), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_can_contain_reference(self) -> None:
        result = resolve_env({"A": "${X:-${Y:-deep}}"}, {"Y": "found"})
        self.assertEqual(result.as_dict(), {"A": "found"})
        result = resolve_env({"A": "${X:-${Y:-deep}}"}, {})
        self.assertEqual(result.as_dict(), {"A": "deep"})

    def test_default_can_reference_a_layer(self) -> None:
        result = resolve_env({"A": "${X:-${B}}", "B": "layer"}, {})
        self.assertEqual(result.as_dict(), {"A": "layer", "B": "layer"})

    def test_default_may_contain_colon_dash_and_dollar(self) -> None:
        result = resolve_env({"A": "${X:-a:-b$c}"}, {})
        self.assertEqual(result.as_dict(), {"A": "a:-b$c"})

    def test_dollar_without_brace_is_literal(self) -> None:
        result = resolve_env({"A": "cost $5 and $ alone"})
        self.assertEqual(result.as_dict(), {"A": "cost $5 and $ alone"})

    def test_stray_closing_brace_at_top_level_is_literal(self) -> None:
        result = resolve_env({"A": "a}b"})
        self.assertEqual(result.as_dict(), {"A": "a}b"})

    def test_same_reference_twice(self) -> None:
        result = resolve_env({"A": "${X}${X}"}, {"X": "ab"})
        self.assertEqual(result.as_dict(), {"A": "abab"})

    def test_value_containing_dollar_is_not_reexpanded(self) -> None:
        result = resolve_env({"A": "${X}"}, {"X": "${Y}"})
        self.assertEqual(result.as_dict(), {"A": "${Y}"})

    def test_result_is_a_resolved_env(self) -> None:
        result = resolve_env({"A": "1"})
        self.assertIsInstance(result, ResolvedEnv)
        self.assertIsInstance(result.values, tuple)
        self.assertIsInstance(result.missing, tuple)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_no_templates(self) -> None:
        result = resolve_env({})
        self.assertEqual(result, ResolvedEnv(values=(), missing=()))
        self.assertEqual(result.as_dict(), {})

    def test_environ_none_is_same_as_empty(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}, None), resolve_env({"A": "x"}, {}))

    def test_empty_template_string(self) -> None:
        self.assertEqual(resolve_env({"A": ""}).as_dict(), {"A": ""})

    def test_empty_environ_mapping_with_missing_reference_is_strict_error(self) -> None:
        with self.assertRaises(EnvMissingError):
            resolve_env({"A": "${X}"}, {})

    def test_empty_environ_value_without_default_is_not_missing(self) -> None:
        result = resolve_env({"A": "${X}"}, {"X": ""})
        self.assertEqual(result.as_dict(), {"A": ""})
        self.assertEqual(result.missing, ())

    def test_empty_layer_value_falls_back_to_default(self) -> None:
        result = resolve_env({"A": "${B:-fallback}", "B": ""})
        self.assertEqual(result.as_dict(), {"A": "fallback", "B": ""})

    def test_empty_layer_value_without_default_is_kept(self) -> None:
        result = resolve_env({"A": "${B}", "B": ""})
        self.assertEqual(result.as_dict(), {"A": "", "B": ""})

    def test_values_sorted_by_name(self) -> None:
        result = resolve_env({"Z": "1", "A": "2", "M": "3", "_b": "4"})
        self.assertEqual([name for name, _ in result.values], ["A", "M", "Z", "_b"])

    def test_ordering_independent_of_insertion(self) -> None:
        first = resolve_env({"B": "${A}", "A": "x"})
        second = resolve_env({"A": "x", "B": "${A}"})
        self.assertEqual(first, second)

    def test_missing_sorted_and_deduplicated(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env({"Q": "${Z}${Y}", "P": "${Y}${Z}"})
        self.assertEqual([item.name for item in ctx.exception.missing], ["Y", "Z"])
        self.assertEqual(ctx.exception.missing[0].referenced_by, ("P", "Q"))

    def test_nesting_at_limit_is_accepted(self) -> None:
        templates = {f"V{i}": "${V%d}" % (i + 1) for i in range(MAX_DEPTH - 1)}
        templates[f"V{MAX_DEPTH - 1}"] = "end"
        result = resolve_env(templates)
        self.assertEqual(result.as_dict()["V0"], "end")

    def test_layer_chain_over_limit_raises(self) -> None:
        templates = {f"V{i}": "${V%d}" % (i + 1) for i in range(MAX_DEPTH + 5)}
        templates[f"V{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env(templates)
        self.assertNotIsInstance(ctx.exception, EnvCycleError)

    def test_default_nesting_over_limit_raises(self) -> None:
        text = "${X:-" * (MAX_DEPTH + 2) + "v" + "}" * (MAX_DEPTH + 2)
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A": text}, {"X": "1"})


class TestMissingDiagnostics(unittest.TestCase):
    def test_non_strict_expands_missing_to_empty(self) -> None:
        result = resolve_env({"A": "[${X}]"}, {}, strict=False)
        self.assertEqual(result.as_dict(), {"A": "[]"})
        self.assertEqual(result.missing, (MissingKey(name="X", referenced_by=("A",)),))

    def test_non_strict_reports_all_missing_sorted(self) -> None:
        result = resolve_env({"B": "${Y}", "A": "${X}${Y}"}, {}, strict=False)
        self.assertEqual(
            result.missing,
            (MissingKey("X", ("A",)), MissingKey("Y", ("A", "B"))),
        )

    def test_strict_error_lists_missing_keys(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env({"A": "${X}", "B": "${W}"}, {})
        self.assertEqual(
            ctx.exception.missing,
            (MissingKey("W", ("B",)), MissingKey("X", ("A",))),
        )
        self.assertIn("W, X", str(ctx.exception))
        self.assertIsInstance(ctx.exception, EnvTemplateError)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_default_suppresses_missing_diagnostic(self) -> None:
        result = resolve_env({"A": "${X:-1}"}, {}, strict=False)
        self.assertEqual(result.missing, ())

    def test_unused_default_reference_is_not_reported(self) -> None:
        result = resolve_env({"A": "${X:-${Y}}"}, {"X": "set"}, strict=False)
        self.assertEqual(result.as_dict(), {"A": "set"})
        self.assertEqual(result.missing, ())

    def test_missing_inside_default_is_reported(self) -> None:
        with self.assertRaises(EnvMissingError) as ctx:
            resolve_env({"A": "${X:-${Y}}"}, {})
        self.assertEqual(ctx.exception.missing, (MissingKey("Y", ("A",)),))

    def test_missing_key_dataclass_is_frozen(self) -> None:
        key = MissingKey("X", ("A",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            key.name = "Y"  # type: ignore[misc]

    def test_strict_true_is_default(self) -> None:
        with self.assertRaises(EnvMissingError):
            resolve_env({"A": "${X}"})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_step_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_reported_from_its_first_member(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "x${B}", "B": "${C}", "C": "${B}"})
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${X:-${A}}"}, {})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_detected_even_when_non_strict(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${B}", "B": "${A}"}, strict=False)

    def test_cycle_message(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_self_reference_shadows_environ_and_is_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env({"A": "${A:-fallback}"}, {"A": "env"})

    def test_environ_value_with_same_name_as_other_layer_is_not_cycle(self) -> None:
        result = resolve_env({"A": "${B:-fallback}"}, {"B": "env"})
        self.assertEqual(result.as_dict(), {"A": "env"})

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        result = resolve_env({"A": "${C}", "B": "${C}", "C": "c"})
        self.assertEqual(result.as_dict(), {"A": "c", "B": "c", "C": "c"})


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax(self, text: str) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A": text}, {"X": "1"})

    def test_unterminated_reference(self) -> None:
        self.assert_syntax("${X")

    def test_unterminated_default(self) -> None:
        self.assert_syntax("${X:-abc")

    def test_empty_braces(self) -> None:
        self.assert_syntax("${}")

    def test_name_starting_with_digit(self) -> None:
        self.assert_syntax("${1X}")

    def test_name_with_dash(self) -> None:
        self.assert_syntax("${A-B}")

    def test_posix_minus_without_colon_rejected(self) -> None:
        self.assert_syntax("${X-default}")

    def test_garbage_after_name(self) -> None:
        self.assert_syntax("${X:=d}")

    def test_space_inside_braces(self) -> None:
        self.assert_syntax("${ X}")

    def test_syntax_error_is_template_error(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env({"A": "${X"})

    def test_invalid_template_name_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"1BAD": "x"})
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A-B": "x"})
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"": "x"})

    def test_trailing_newline_in_name_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A\n": "x"})

    def test_reference_name_with_newline_is_not_matched(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env({"A": "${X\n}"}, {"X": "1"})


class TestTypeErrors(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        for bad in (["A"], "A=1", None, 3, [("A", "1")]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env(bad)  # type: ignore[arg-type]

    def test_environ_must_be_mapping_or_none(self) -> None:
        for bad in ([("A", "1")], "A=1", 0, False, []):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({"A": "x"}, bad)  # type: ignore[arg-type]

    def test_empty_list_environ_is_error_not_default(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, [])  # type: ignore[arg-type]

    def test_empty_string_environ_is_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, "")  # type: ignore[arg-type]

    def test_template_name_must_be_str(self) -> None:
        for bad in (1, None, ("A",), b"A"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({bad: "x"})  # type: ignore[dict-item]

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["x"], b"x", True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_environ_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x"}, {1: "y"})  # type: ignore[dict-item]

    def test_environ_value_must_be_str(self) -> None:
        for bad in (None, 1, ["y"], {"y": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({"A": "x"}, {"Y": bad})  # type: ignore[dict-item]

    def test_strict_must_be_bool(self) -> None:
        for bad in (0, 1, None, "yes", []):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    resolve_env({"A": "x"}, {}, strict=bad)  # type: ignore[arg-type]

    def test_mixed_key_types_raise_type_error_not_comparison_error(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "x", 2: "y"})  # type: ignore[dict-item]

    def test_unrelated_environ_names_are_ignored(self) -> None:
        result = resolve_env({"A": "${X}"}, {"X": "1", "not a name": "2", "1X": "3"})
        self.assertEqual(result.as_dict(), {"A": "1"})


class TestDataclasses(unittest.TestCase):
    def test_resolved_env_is_frozen(self) -> None:
        result = resolve_env({"A": "x"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_resolved_env_equality(self) -> None:
        self.assertEqual(resolve_env({"A": "x"}), resolve_env({"A": "x"}))
        self.assertNotEqual(resolve_env({"A": "x"}), resolve_env({"A": "y"}))


if __name__ == "__main__":
    unittest.main()
