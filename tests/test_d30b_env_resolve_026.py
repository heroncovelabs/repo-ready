"""Deterministic unit tests for repo_ready.d30b_env_resolve_026."""

from __future__ import annotations

import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d30b_env_resolve_026 import (
    MAX_NESTING,
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolveError,
    EnvSyntaxError,
    Literal,
    ResolvedEnv,
    Reference,
    Template,
    missing_keys,
    parse_template,
    resolve_env_templates,
)


def resolved(templates, environ=None) -> dict[str, str]:
    return resolve_env_templates(templates, environ).as_dict()


class TestParseLiteral(unittest.TestCase):
    def test_plain_text_is_one_literal(self) -> None:
        self.assertEqual(parse_template("hello").segments, (Literal("hello"),))

    def test_empty_text_has_no_segments(self) -> None:
        self.assertEqual(parse_template("").segments, ())

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(parse_template("$5 $x").segments, (Literal("$5 $x"),))

    def test_lone_closing_brace_is_literal_at_top_level(self) -> None:
        self.assertEqual(parse_template("a}b").segments, (Literal("a}b"),))

    def test_non_ascii_literal_is_kept(self) -> None:
        self.assertEqual(parse_template("café ✓").segments, (Literal("café ✓"),))


class TestParseReferences(unittest.TestCase):
    def test_bare_reference(self) -> None:
        self.assertEqual(parse_template("${HOST}").segments, (Reference("HOST", None),))

    def test_reference_with_empty_default(self) -> None:
        self.assertEqual(parse_template("${HOST:-}").segments, (Reference("HOST", ()),))

    def test_reference_with_literal_default(self) -> None:
        self.assertEqual(
            parse_template("${PORT:-8080}").segments,
            (Reference("PORT", (Literal("8080"),)),),
        )

    def test_mixed_literals_and_references_keep_order(self) -> None:
        self.assertEqual(
            parse_template("http://${HOST}:${PORT:-80}/x"),
            Template(
                (
                    Literal("http://"),
                    Reference("HOST"),
                    Literal(":"),
                    Reference("PORT", (Literal("80"),)),
                    Literal("/x"),
                )
            ),
        )

    def test_nested_default_is_parsed_as_references(self) -> None:
        self.assertEqual(
            parse_template("${A:-${B:-z}}").segments,
            (Reference("A", (Reference("B", (Literal("z"),)),)),),
        )

    def test_default_stops_at_first_closing_brace(self) -> None:
        self.assertEqual(
            parse_template("${A:-x}y}").segments,
            (Reference("A", (Literal("x"),)), Literal("y}")),
        )

    def test_name_boundaries_accepted(self) -> None:
        self.assertEqual(parse_template("${_}").segments, (Reference("_"),))
        self.assertEqual(parse_template("${a9_Z}").segments, (Reference("a9_Z"),))

    def test_reference_name_must_not_start_with_digit(self) -> None:
        with self.assertRaises(EnvSyntaxError) as ctx:
            parse_template("${9X}")
        self.assertEqual(ctx.exception.position, 2)

    def test_empty_reference_name_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${}")

    def test_unterminated_reference_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${HOST")

    def test_dollar_brace_at_end_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("abc${")

    def test_unterminated_default_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError) as ctx:
            parse_template("${A:-abc")
        self.assertIn("unterminated", str(ctx.exception))

    def test_default_without_colon_dash_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A-x}")

    def test_space_after_name_is_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            parse_template("${A }")

    def test_nesting_at_limit_is_accepted(self) -> None:
        text = "${A:-" * MAX_NESTING + "x" + "}" * MAX_NESTING
        parse_template(text)

    def test_nesting_beyond_limit_is_syntax_error(self) -> None:
        text = "${A:-" * (MAX_NESTING + 1) + "x" + "}" * (MAX_NESTING + 1)
        with self.assertRaises(EnvSyntaxError):
            parse_template(text)

    def test_parse_rejects_non_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_template(bad)  # type: ignore[arg-type]

    def test_syntax_error_is_resolve_error_and_value_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template("${")
        with self.assertRaises(ValueError):
            parse_template("${")


class TestDataclassValidation(unittest.TestCase):
    def test_literal_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            Literal(5)  # type: ignore[arg-type]

    def test_reference_rejects_bad_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            Reference("a b")
        with self.assertRaises(EnvResolveError):
            Reference("a\n")  # trailing newline must not pass

    def test_reference_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            Reference(None)  # type: ignore[arg-type]

    def test_reference_default_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", [Literal("x")])  # type: ignore[arg-type]

    def test_reference_default_items_must_be_segments(self) -> None:
        with self.assertRaises(TypeError):
            Reference("A", ("x",))  # type: ignore[arg-type]

    def test_template_rejects_non_tuple(self) -> None:
        with self.assertRaises(TypeError):
            Template([Literal("x")])  # type: ignore[arg-type]

    def test_template_rejects_non_segment_items(self) -> None:
        with self.assertRaises(TypeError):
            Template((None,))  # type: ignore[arg-type]

    def test_resolved_env_rejects_non_pairs(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", "1", "x"),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ResolvedEnv(["A"])  # type: ignore[arg-type]

    def test_resolved_env_rejects_bad_name_and_value(self) -> None:
        with self.assertRaises(EnvResolveError):
            ResolvedEnv((("1A", "x"),))
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", 1),))  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        ref = Reference("A")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ref.name = "B"  # type: ignore[misc]


class TestResolveHappyPath(unittest.TestCase):
    def test_empty_templates_resolve_to_empty(self) -> None:
        result = resolve_env_templates({})
        self.assertEqual(result, ResolvedEnv(()))
        self.assertEqual(result.as_dict(), {})

    def test_literal_only_template(self) -> None:
        self.assertEqual(resolved({"A": "plain"}), {"A": "plain"})

    def test_empty_template_text_resolves_to_empty_string(self) -> None:
        self.assertEqual(resolved({"A": ""}), {"A": ""})

    def test_environ_value_substituted_verbatim(self) -> None:
        self.assertEqual(resolved({"A": "${B}"}, {"B": "${C}"}), {"A": "${C}"})

    def test_default_used_when_absent(self) -> None:
        self.assertEqual(resolved({"A": "${B:-fallback}"}), {"A": "fallback"})

    def test_default_ignored_when_environ_has_value(self) -> None:
        self.assertEqual(resolved({"A": "${B:-fallback}"}, {"B": "real"}), {"A": "real"})

    def test_empty_environ_value_counts_as_defined(self) -> None:
        self.assertEqual(resolved({"A": "${B:-fallback}"}, {"B": ""}), {"A": ""})

    def test_empty_default(self) -> None:
        self.assertEqual(resolved({"A": "x${B:-}y"}), {"A": "xy"})

    def test_templates_take_precedence_over_environ(self) -> None:
        self.assertEqual(
            resolved({"A": "${B}", "B": "tpl"}, {"B": "env"}),
            {"A": "tpl", "B": "tpl"},
        )

    def test_layered_chain_resolves_recursively(self) -> None:
        templates = {"A": "${B}/a", "B": "${C}/b", "C": "root"}
        self.assertEqual(resolved(templates), {"A": "root/b/a", "B": "root/b", "C": "root"})

    def test_nested_default_resolves_inner_reference(self) -> None:
        self.assertEqual(resolved({"A": "${X:-${Y:-deep}}"}), {"A": "deep"})
        self.assertEqual(resolved({"A": "${X:-${Y:-deep}}"}, {"Y": "env"}), {"A": "env"})

    def test_default_containing_template_reference(self) -> None:
        templates = {"A": "${B:-${C}}", "C": "from-c"}
        self.assertEqual(resolved(templates)["A"], "from-c")

    def test_multiple_references_in_one_template(self) -> None:
        self.assertEqual(
            resolved({"URL": "http://${HOST:-localhost}:${PORT:-8080}"}),
            {"URL": "http://localhost:8080"},
        )

    def test_environ_none_equals_empty_environ(self) -> None:
        self.assertEqual(
            resolve_env_templates({"A": "x"}, None), resolve_env_templates({"A": "x"}, {})
        )

    def test_environ_accepts_any_mapping(self) -> None:
        self.assertEqual(resolved({"A": "${B}"}, OrderedDict([("B", "v")])), {"A": "v"})

    def test_lazy_default_is_not_evaluated_when_value_present(self) -> None:
        # Unused default references an undefined key; it must not raise.
        self.assertEqual(resolved({"A": "${B:-${MISSING}}"}, {"B": "ok"}), {"A": "ok"})

    def test_dollar_without_brace_is_literal_in_values(self) -> None:
        self.assertEqual(resolved({"A": "$HOME $"}), {"A": "$HOME $"})

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        count = 3000
        templates = {f"V{i}": f"${{V{i + 1}}}" for i in range(count)}
        templates[f"V{count}"] = "end"
        result = resolved(templates)
        self.assertEqual(result["V0"], "end")
        self.assertEqual(len(result), count + 1)


class TestDeterministicOrdering(unittest.TestCase):
    def test_result_sorted_by_name_regardless_of_input_order(self) -> None:
        forward = resolve_env_templates({"B": "1", "A": "2", "C": "3"})
        backward = resolve_env_templates({"C": "3", "B": "1", "A": "2"})
        self.assertEqual(forward, backward)
        self.assertEqual(forward.values, (("A", "2"), ("B", "1"), ("C", "3")))

    def test_repeated_calls_are_identical(self) -> None:
        templates = {"Z": "${Y}", "Y": "${X:-x}", "X": "${W:-w}"}
        self.assertEqual(resolve_env_templates(templates, {}), resolve_env_templates(templates, {}))

    def test_uppercase_sorts_before_lowercase(self) -> None:
        result = resolve_env_templates({"b": "1", "B": "2", "_": "3"})
        self.assertEqual([name for name, _ in result.values], ["B", "_", "b"])

    def test_missing_keys_sorted_and_unique(self) -> None:
        templates = {"A": "${Z}${Y}${Z}", "B": "${X}"}
        self.assertEqual(missing_keys(templates), ("X", "Y", "Z"))


class TestMissingKeys(unittest.TestCase):
    def test_undefined_key_raises_with_name_and_chain(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env_templates({"A": "${B}", "B": "${NOPE}"})
        self.assertEqual(ctx.exception.name, "NOPE")
        self.assertEqual(ctx.exception.chain, ("A", "B"))
        self.assertIn("NOPE", str(ctx.exception))
        self.assertIn("A -> B", str(ctx.exception))

    def test_top_level_missing_has_single_name_in_chain(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env_templates({"A": "${NOPE}"})
        self.assertEqual(ctx.exception.chain, ("A",))

    def test_missing_key_inside_default_used_is_reported(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_env_templates({"A": "${B:-${NOPE}}"})
        self.assertEqual(ctx.exception.name, "NOPE")

    def test_missing_key_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_templates({"A": "${NOPE}"})

    def test_missing_keys_reports_instead_of_raising(self) -> None:
        self.assertEqual(missing_keys({"A": "${NOPE}", "B": "${OK:-x}"}), ("NOPE",))

    def test_missing_keys_empty_when_all_defined(self) -> None:
        self.assertEqual(missing_keys({"A": "${B}"}, {"B": "1"}), ())

    def test_missing_keys_ignores_defaulted_references(self) -> None:
        self.assertEqual(missing_keys({"A": "${B:-x}"}), ())

    def test_missing_keys_none_environ_and_empty_templates(self) -> None:
        self.assertEqual(missing_keys({}), ())
        self.assertEqual(missing_keys({}, None), ())


class TestCycles(unittest.TestCase):
    def test_two_node_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_templates({"A": "${B}", "B": "${A}"})
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_templates({"A": "${A:-x}"})
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_inside_unused_default_is_still_detected(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env_templates({"A": "${B:-${C}}", "C": "${A}"}, {"B": "set"})

    def test_cycle_reachable_from_acyclic_node_reports_cycle_only(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_templates({"TOP": "${X}", "X": "${Y}", "Y": "${X}"})
        self.assertEqual(ctx.exception.cycle, ("X", "Y", "X"))

    def test_cycle_detected_before_missing_key(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env_templates({"A": "${B}${NOPE}", "B": "${A}"})

    def test_cycle_error_is_resolve_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_templates({"A": "${A}"})

    def test_missing_keys_also_checks_cycles(self) -> None:
        with self.assertRaises(EnvCycleError):
            missing_keys({"A": "${B}", "B": "${A}"})

    def test_self_reference_shadowing_environ_is_cycle(self) -> None:
        # A name defined in templates shadows environ, so ${A} inside A is a cycle.
        with self.assertRaises(EnvCycleError):
            resolve_env_templates({"A": "${A}"}, {"A": "from-env"})

    def test_long_cycle_reports_full_path(self) -> None:
        templates = {f"N{i}": f"${{N{(i + 1) % 5}}}" for i in range(5)}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env_templates(templates)
        self.assertEqual(ctx.exception.cycle[0], ctx.exception.cycle[-1])
        self.assertEqual(len(ctx.exception.cycle), 6)

    def test_cycle_does_not_fire_for_diamond(self) -> None:
        templates = {"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}
        self.assertEqual(resolved(templates)["A"], "dd")


class TestInvalidInputs(unittest.TestCase):
    def test_templates_must_be_mapping(self) -> None:
        for bad in (None, [("A", "x")], "A=x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates(bad)  # type: ignore[arg-type]

    def test_environ_must_be_mapping_or_none(self) -> None:
        for bad in ([("A", "x")], "A=x", 0, False, ()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates({}, bad)  # type: ignore[arg-type]

    def test_empty_wrong_type_environ_is_not_treated_as_none(self) -> None:
        for bad in ([], "", 0, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates({"A": "x"}, bad)  # type: ignore[arg-type]

    def test_template_key_must_be_str(self) -> None:
        for bad in (1, None, ("A",), b"A"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates({bad: "x"})  # type: ignore[dict-item]

    def test_template_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "a-b", "a b", "A\n", "é"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_env_templates({bad: "x"})

    def test_template_value_must_be_str(self) -> None:
        for bad in (None, 1, ["x"], b"x", ("x",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates({"A": bad})  # type: ignore[dict-item]

    def test_bad_template_value_in_unused_record_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_templates({"A": "x", "B": 5})  # type: ignore[dict-item]

    def test_malformed_template_value_raises_syntax_error(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env_templates({"A": "${B"})

    def test_malformed_template_in_unused_record_still_rejected(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            resolve_env_templates({"A": "x", "B": "${"}, {"A": "1"})

    def test_environ_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_templates({}, {1: "x"})  # type: ignore[dict-item]

    def test_environ_value_must_be_str(self) -> None:
        for bad in (None, 1, ["x"], b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env_templates({}, {"A": bad})  # type: ignore[dict-item]

    def test_environ_key_must_be_valid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_templates({}, {"A=B": "x"})

    def test_unused_bad_environ_record_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env_templates({"A": "x"}, {"B": None})  # type: ignore[dict-item]

    def test_missing_keys_validates_inputs_too(self) -> None:
        with self.assertRaises(TypeError):
            missing_keys(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            missing_keys({"A": 1})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            missing_keys({}, [])  # type: ignore[arg-type]

    def test_missing_keys_rejects_malformed_template(self) -> None:
        with self.assertRaises(EnvSyntaxError):
            missing_keys({"A": "${"})

    def test_missing_keys_rejects_bad_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            missing_keys({"bad name": "x"})

    def test_newline_terminated_name_is_not_accepted(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env_templates({"A\n": "x"})


class TestImmutability(unittest.TestCase):
    def test_inputs_not_modified(self) -> None:
        templates = {"A": "${B:-x}"}
        environ = {"B": "y"}
        resolve_env_templates(templates, environ)
        self.assertEqual(templates, {"A": "${B:-x}"})
        self.assertEqual(environ, {"B": "y"})

    def test_result_is_frozen(self) -> None:
        result = resolve_env_templates({"A": "x"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_as_dict_returns_fresh_copy(self) -> None:
        result = resolve_env_templates({"A": "x"})
        result.as_dict()["A"] = "changed"
        self.assertEqual(result.as_dict(), {"A": "x"})


if __name__ == "__main__":
    unittest.main()
