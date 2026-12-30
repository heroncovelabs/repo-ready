import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30a_env_resolve_066 import (
    MAX_DEPTH,
    CycleError,
    EnvResolution,
    EnvResolveError,
    Literal,
    MissingKeyError,
    Ref,
    ResolvedVar,
    TemplateSyntaxError,
    parse_template,
    referenced_names,
    resolve_env,
)


def values(result: EnvResolution) -> dict[str, str]:
    return result.to_dict()


class TestHappyPaths(unittest.TestCase):
    def test_plain_literal_template(self) -> None:
        result = resolve_env({"A": "hello"})
        self.assertEqual(values(result), {"A": "hello"})

    def test_reference_to_layer(self) -> None:
        result = resolve_env({"A": "${HOST}:8080"}, [{"HOST": "db"}])
        self.assertEqual(values(result), {"A": "db:8080"})

    def test_default_used_when_undefined(self) -> None:
        result = resolve_env({"A": "${PORT:-5432}"})
        self.assertEqual(values(result), {"A": "5432"})

    def test_default_ignored_when_defined(self) -> None:
        result = resolve_env({"A": "${PORT:-5432}"}, [{"PORT": "6000"}])
        self.assertEqual(values(result), {"A": "6000"})

    def test_default_used_when_defined_empty(self) -> None:
        result = resolve_env({"A": "${PORT:-5432}"}, [{"PORT": ""}])
        self.assertEqual(values(result), {"A": "5432"})

    def test_empty_default_expands_to_empty(self) -> None:
        result = resolve_env({"A": "x${B:-}y"})
        self.assertEqual(values(result), {"A": "xy"})

    def test_nested_reference_inside_default(self) -> None:
        result = resolve_env({"A": "${PRIMARY:-${SECONDARY:-last}}"}, [{"SECONDARY": "two"}])
        self.assertEqual(values(result), {"A": "two"})

    def test_braces_inside_default_are_balanced(self) -> None:
        result = resolve_env({"A": "${X:-{a}b}"})
        self.assertEqual(values(result), {"A": "{a}b"})

    def test_templates_have_priority_over_layers(self) -> None:
        result = resolve_env({"A": "one", "B": "${A}"}, [{"A": "two"}])
        self.assertEqual(values(result), {"A": "one", "B": "one"})

    def test_first_layer_wins(self) -> None:
        result = resolve_env({"A": "${X}"}, [{"X": "first"}, {"X": "second"}])
        self.assertEqual(values(result), {"A": "first"})

    def test_later_layer_used_when_earlier_lacks_name(self) -> None:
        result = resolve_env({"A": "${X}"}, [{"Y": "1"}, {"X": "second"}])
        self.assertEqual(values(result), {"A": "second"})

    def test_layer_values_are_templates(self) -> None:
        result = resolve_env({"A": "${B}"}, [{"B": "${C:-deep}"}])
        self.assertEqual(values(result), {"A": "deep"})

    def test_chained_templates_resolve(self) -> None:
        result = resolve_env({"A": "${B}-a", "B": "${C}-b", "C": "c"})
        self.assertEqual(values(result), {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_dollar_without_brace_is_literal(self) -> None:
        result = resolve_env({"A": "$HOME and $ and }"})
        self.assertEqual(values(result), {"A": "$HOME and $ and }"})

    def test_result_is_frozen_dataclass(self) -> None:
        result = resolve_env({"A": "a"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ("X",)  # type: ignore[misc]

    def test_resolved_var_fields(self) -> None:
        result = resolve_env({"A": "a"})
        self.assertEqual(result.values, (ResolvedVar("A", "a"),))

    def test_mapping_accepts_ordered_dict(self) -> None:
        result = resolve_env(OrderedDict([("A", "1")]), (OrderedDict([("X", "2")]),))
        self.assertEqual(values(result), {"A": "1"})


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_templates(self) -> None:
        result = resolve_env({})
        self.assertEqual(result, EnvResolution(values=(), missing=()))

    def test_no_layers_default_argument(self) -> None:
        self.assertEqual(values(resolve_env({"A": "${B:-x}"})), {"A": "x"})

    def test_empty_layers_sequence(self) -> None:
        self.assertEqual(values(resolve_env({"A": "a"}, [])), {"A": "a"})

    def test_empty_layer_mapping(self) -> None:
        self.assertEqual(values(resolve_env({"A": "a"}, [{}])), {"A": "a"})

    def test_empty_template_string(self) -> None:
        self.assertEqual(values(resolve_env({"A": ""})), {"A": ""})

    def test_empty_layer_value_is_defined_for_plain_reference(self) -> None:
        result = resolve_env({"A": "[${X}]"}, [{"X": ""}])
        self.assertEqual(values(result), {"A": "[]"})
        self.assertEqual(result.missing, ())

    def test_single_character_name(self) -> None:
        self.assertEqual(values(resolve_env({"_": "${a}"}, [{"a": "v"}])), {"_": "v"})

    def test_long_chain_below_depth_limit(self) -> None:
        names = [f"V{i}" for i in range(MAX_DEPTH - 2)]
        templates = {names[i]: "${" + names[i + 1] + "}" for i in range(len(names) - 1)}
        templates[names[-1]] = "end"
        result = resolve_env(templates)
        self.assertEqual(values(result)[names[0]], "end")

    def test_chain_at_depth_limit_raises(self) -> None:
        names = [f"V{i}" for i in range(MAX_DEPTH + 5)]
        templates = {names[i]: "${" + names[i + 1] + "}" for i in range(len(names) - 1)}
        templates[names[-1]] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(templates)
        self.assertIn("nesting exceeds", str(ctx.exception))

    def test_large_value_without_references(self) -> None:
        big = "x" * 100_000
        self.assertEqual(values(resolve_env({"A": big}))["A"], big)

    def test_unicode_literal_text(self) -> None:
        self.assertEqual(values(resolve_env({"A": "héllo ✓"})), {"A": "héllo ✓"})


class TestDeterministicOrdering(unittest.TestCase):
    def test_values_sorted_by_name(self) -> None:
        result = resolve_env({"ZED": "z", "ALPHA": "a", "MID": "m"})
        self.assertEqual([v.name for v in result.values], ["ALPHA", "MID", "ZED"])

    def test_insertion_order_does_not_change_result(self) -> None:
        first = resolve_env({"B": "${A}", "A": "1"})
        second = resolve_env({"A": "1", "B": "${A}"})
        self.assertEqual(first, second)

    def test_missing_sorted_and_unique(self) -> None:
        result = resolve_env({"A": "${Z}${M}${Z}"}, strict=False)
        self.assertEqual(result.missing, ("M", "Z"))

    def test_repeated_calls_identical(self) -> None:
        templates = {"A": "${B:-${C}}", "C": "c"}
        self.assertEqual(resolve_env(templates), resolve_env(templates))


class TestMissingKeys(unittest.TestCase):
    def test_missing_name_raises_strict(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.path, ("A",))

    def test_missing_diagnostic_includes_reference_path(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env({"A": "${B}", "B": "${C}"})
        self.assertEqual(ctx.exception.path, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))
        self.assertIn("'C'", str(ctx.exception))

    def test_missing_is_env_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "${NOPE}"})

    def test_default_prevents_missing_error(self) -> None:
        self.assertEqual(values(resolve_env({"A": "${NOPE:-ok}"})), {"A": "ok"})

    def test_non_strict_expands_missing_to_empty(self) -> None:
        result = resolve_env({"A": "x${NOPE}y"}, strict=False)
        self.assertEqual(values(result), {"A": "xy"})
        self.assertEqual(result.missing, ("NOPE",))

    def test_non_strict_default_is_not_reported_missing(self) -> None:
        result = resolve_env({"A": "${NOPE:-d}"}, strict=False)
        self.assertEqual(result.missing, ())
        self.assertEqual(values(result), {"A": "d"})

    def test_non_strict_reports_missing_in_unused_branch_only_when_expanded(self) -> None:
        result = resolve_env({"A": "${X:-${NOPE}}"}, [{"X": "set"}], strict=False)
        self.assertEqual(values(result), {"A": "set"})
        self.assertEqual(result.missing, ())

    def test_missing_in_unreferenced_template_still_resolved(self) -> None:
        with self.assertRaises(MissingKeyError):
            resolve_env({"A": "a", "B": "${NOPE}"})


class TestCycles(unittest.TestCase):
    def test_direct_self_reference(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env({"A": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_three_cycle_reports_only_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_env({"X": "${A}", "A": "${B}", "B": "${C}", "C": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))

    def test_cycle_through_layer(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${B}"}, [{"B": "${A}"}])

    def test_cycle_inside_default(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${B:-${A}}"})

    def test_self_reference_with_default_is_cycle(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${A:-x}"})

    def test_cycle_raises_even_in_non_strict_mode(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env({"A": "${B}", "B": "${A}"}, strict=False)

    def test_cycle_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(CycleError, EnvResolveError))


class TestParsing(unittest.TestCase):
    def test_parse_literal_only(self) -> None:
        self.assertEqual(parse_template("abc"), (Literal("abc"),))

    def test_parse_empty(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_parse_ref_without_default(self) -> None:
        self.assertEqual(parse_template("${A}"), (Ref("A"),))

    def test_parse_ref_with_empty_default(self) -> None:
        self.assertEqual(parse_template("${A:-}"), (Ref("A", ()),))

    def test_parse_mixed(self) -> None:
        self.assertEqual(
            parse_template("x${A:-y}z"),
            (Literal("x"), Ref("A", (Literal("y"),)), Literal("z")),
        )

    def test_nodes_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Literal("a").text = "b"  # type: ignore[misc]

    def test_referenced_names_includes_defaults(self) -> None:
        self.assertEqual(referenced_names("${B:-${A}}${C}${B}"), ("A", "B", "C"))

    def test_referenced_names_empty(self) -> None:
        self.assertEqual(referenced_names("plain"), ())

    def test_referenced_names_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            referenced_names(None)  # type: ignore[arg-type]


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("${A")
        self.assertEqual(ctx.exception.position, 3)

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-b")

    def test_unbalanced_brace_inside_default_is_unterminated(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-{b}")

    def test_nested_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A:-${B}")

    def test_empty_reference_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            parse_template("${}")
        self.assertEqual(ctx.exception.position, 2)

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${1A}")

    def test_bad_operator(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("${A-b}")

    def test_bare_dollar_brace_at_end(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            parse_template("abc${")

    def test_syntax_error_is_env_resolve_error(self) -> None:
        self.assertTrue(issubclass(TemplateSyntaxError, EnvResolveError))

    def test_resolve_reports_syntax_error_with_record_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_env({"A": "ok"}, [{"B": "${oops"}])
        self.assertIn("layers[0]", str(ctx.exception))
        self.assertIn("'B'", str(ctx.exception))

    def test_syntax_error_in_unused_layer_record_still_raises(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "a"}, [{"UNUSED": "${"}])

    def test_syntax_error_in_unused_template_still_raises(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env({"A": "a", "B": "${"})


class TestInvalidInputTypes(unittest.TestCase):
    def test_parse_rejects_non_str(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]

    def test_templates_must_be_mapping(self) -> None:
        for bad in (None, [("A", "a")], "A=a", ()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env(bad)  # type: ignore[arg-type]

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["a"], b"a", True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": bad})  # type: ignore[dict-item]

    def test_template_key_must_be_str(self) -> None:
        for bad in (None, 1, ("A",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({bad: "a"})  # type: ignore[dict-item]

    def test_template_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "A.B", "${A}"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_env({bad: "a"})

    def test_layers_must_be_sequence_not_string(self) -> None:
        for bad in ("abc", b"abc", bytearray(b"x"), {"A": "a"}, None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, bad)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (None, [("A", "a")], "A=a", ["A"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, [bad])  # type: ignore[list-item]

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 0, False, [], ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, [{"X": bad}])  # type: ignore[dict-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [{1: "x"}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env({"A": "a"}, [{"bad name": "x"}])

    def test_unused_bad_layer_record_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, [{"UNUSED": 42}])  # type: ignore[dict-item]

    def test_strict_must_be_bool(self) -> None:
        for bad in (0, 1, None, "yes", []):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env({"A": "a"}, strict=bad)  # type: ignore[arg-type]

    def test_empty_list_layers_is_valid_not_default_confusion(self) -> None:
        self.assertEqual(values(resolve_env({"A": "a"}, [])), {"A": "a"})

    def test_empty_string_layers_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "a"}, "")  # type: ignore[arg-type]


class TestResultTypes(unittest.TestCase):
    def test_result_types(self) -> None:
        result = resolve_env({"A": "${B:-x}"}, strict=False)
        self.assertIsInstance(result, EnvResolution)
        self.assertIsInstance(result.values, tuple)
        self.assertIsInstance(result.values[0], ResolvedVar)
        self.assertIsInstance(result.missing, tuple)

    def test_to_dict_round_trip(self) -> None:
        result = resolve_env({"B": "2", "A": "1"})
        self.assertEqual(result.to_dict(), {"A": "1", "B": "2"})
        self.assertEqual(list(result.to_dict()), ["A", "B"])


if __name__ == "__main__":
    unittest.main()
