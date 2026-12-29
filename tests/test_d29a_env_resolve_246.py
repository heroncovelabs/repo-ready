import dataclasses
import unittest

from repo_ready.d29a_env_resolve_246 import (
    MAX_DEPTH,
    CycleError,
    EnvResolveError,
    MissingKeyError,
    ResolvedEnv,
    TemplateSyntaxError,
    resolve_env,
    resolve_template,
)


class TestResolveTemplateHappyPath(unittest.TestCase):
    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(resolve_template("hello world", []), "hello world")

    def test_empty_template_is_empty(self) -> None:
        self.assertEqual(resolve_template("", [{"A": "1"}]), "")

    def test_simple_reference(self) -> None:
        self.assertEqual(resolve_template("x=${A}", [{"A": "1"}]), "x=1")

    def test_default_used_when_undefined(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{}]), "fallback")

    def test_defined_value_beats_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "set"}]), "set")

    def test_empty_value_uses_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", [{}]), "[]")

    def test_empty_value_without_default_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_first_layer_has_precedence(self) -> None:
        layers = [{"A": "high"}, {"A": "low", "B": "b"}]
        self.assertEqual(resolve_template("${A}${B}", layers), "highb")

    def test_empty_first_layer_value_still_wins_over_later_layer(self) -> None:
        layers = [{"A": ""}, {"A": "low"}]
        self.assertEqual(resolve_template("${A}", layers), "")
        self.assertEqual(resolve_template("${A:-d}", layers), "d")

    def test_nested_reference_in_value(self) -> None:
        layers = [{"A": "${B}/x", "B": "root"}]
        self.assertEqual(resolve_template("${A}", layers), "root/x")

    def test_reference_inside_default(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{}]), "deep")
        self.assertEqual(resolve_template("${A:-${B:-deep}}", [{"B": "b"}]), "b")

    def test_default_containing_a_default_value_with_colon(self) -> None:
        self.assertEqual(resolve_template("${A:-a:-b}", [{}]), "a:-b")

    def test_escaped_dollar(self) -> None:
        self.assertEqual(resolve_template("cost $$5 and $$${A}", [{"A": "x"}]), "cost $5 and $x")

    def test_lone_dollar_is_literal(self) -> None:
        self.assertEqual(resolve_template("$ 5 $", []), "$ 5 $")
        self.assertEqual(resolve_template("end$", []), "end$")

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", []), "a}b")

    def test_default_ends_at_first_unmatched_brace(self) -> None:
        self.assertEqual(resolve_template("${A:-a}b}", [{}]), "ab}")

    def test_same_name_referenced_twice(self) -> None:
        self.assertEqual(resolve_template("${A}-${A}", [{"A": "z"}]), "z-z")

    def test_no_layers_with_default(self) -> None:
        self.assertEqual(resolve_template("${A:-d}", []), "d")

    def test_tuple_of_layers_accepted(self) -> None:
        self.assertEqual(resolve_template("${A}", ({"A": "t"},)), "t")

    def test_value_containing_dollar_is_not_reexpanded_literally(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "$$"}]), "$")

    def test_reference_to_name_with_digits_and_underscores(self) -> None:
        self.assertEqual(resolve_template("${_a_1}", [{"_a_1": "ok"}]), "ok")


class TestResolveTemplateErrors(unittest.TestCase):
    def test_missing_key_raises_with_key_and_empty_path(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${NOPE}", [{"A": "1"}])
        self.assertEqual(ctx.exception.key, "NOPE")
        self.assertEqual(ctx.exception.path, ())
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_missing_key_diagnostic_includes_chain(self) -> None:
        layers = [{"A": "${B}", "B": "${C}"}]
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.key, "C")
        self.assertEqual(ctx.exception.path, ("A", "B"))
        self.assertIn("A -> B", str(ctx.exception))

    def test_missing_key_inside_default_without_fallback(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_template("${A:-${B}}", [{}])
        self.assertEqual(ctx.exception.key, "B")

    def test_self_reference_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", [{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle_reports_loop(self) -> None:
        layers = [{"A": "${B}", "B": "${A}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${A}", layers)
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))
        self.assertIn("A -> B -> A", str(ctx.exception))

    def test_cycle_through_default_is_detected(self) -> None:
        with self.assertRaises(CycleError):
            resolve_template("${A:-x}", [{"A": "${A:-x}"}])

    def test_cycle_tail_excludes_non_cyclic_prefix(self) -> None:
        layers = [{"X": "${A}", "A": "${B}", "B": "${A}"}]
        with self.assertRaises(CycleError) as ctx:
            resolve_template("${X}", layers)
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A", [{"A": "1"}])
        self.assertEqual(ctx.exception.position, 3)

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-abc", [{}])

    def test_unterminated_nested_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-${B:-x}", [{}])

    def test_empty_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [])

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [{}])

    def test_name_with_bad_characters(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-B}", [])

    def test_single_dash_default_is_rejected(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-b}", [])

    def test_syntax_error_reported_even_when_value_unused(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-x${", [{"A": "1"}])

    def test_excessive_template_nesting(self) -> None:
        template = "${A:-" * (MAX_DEPTH + 2) + "x" + "}" * (MAX_DEPTH + 2)
        with self.assertRaises(TemplateSyntaxError):
            resolve_template(template, [])

    def test_template_nesting_at_limit_is_accepted(self) -> None:
        depth = MAX_DEPTH - 2
        template = "${A:-" * depth + "x" + "}" * depth
        self.assertEqual(resolve_template(template, []), "x")

    def test_long_reference_chain_hits_depth_limit(self) -> None:
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(MAX_DEPTH + 5)}]
        layers[0][f"K{MAX_DEPTH + 5}"] = "end"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_template("${K0}", layers)
        self.assertIn("deeper than", str(ctx.exception))

    def test_reference_chain_just_inside_limit_resolves(self) -> None:
        count = MAX_DEPTH - 2
        layers = [{f"K{i}": f"${{K{i + 1}}}" for i in range(count)}]
        layers[0][f"K{count}"] = "end"
        self.assertEqual(resolve_template("${K0}", layers), "end")


class TestResolveTemplateTypeChecks(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, 1, b"${A}", ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [])  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", {"A": "1"})  # type: ignore[arg-type]

    def test_layers_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", "AB")  # type: ignore[arg-type]

    def test_layers_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", None)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for bad in (["A"], [("A", "1")], None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [bad])  # type: ignore[list-item]

    def test_layer_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("x", [{1: "a"}])  # type: ignore[dict-item]

    def test_layer_value_must_be_str(self) -> None:
        for bad in (None, 1, True, ["v"], b"v"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template("x", [{"A": bad}])  # type: ignore[dict-item]

    def test_layer_key_must_be_valid_name(self) -> None:
        for bad in ("", "1A", "A-B", "A B"):
            with self.subTest(bad=bad), self.assertRaises(EnvResolveError):
                resolve_template("x", [{bad: "v"}])

    def test_bad_layer_rejected_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("plain", [{"A": "1"}, {"B": 2}])  # type: ignore[dict-item]


class TestResolveEnv(unittest.TestCase):
    def test_empty_layers_give_empty_result(self) -> None:
        result = resolve_env([])
        self.assertEqual(result, ResolvedEnv(()))
        self.assertEqual(result.as_dict(), {})

    def test_empty_layer_gives_empty_result(self) -> None:
        self.assertEqual(resolve_env([{}]).values, ())

    def test_sorted_by_name(self) -> None:
        result = resolve_env([{"ZED": "1", "ALPHA": "2", "MID": "3"}])
        self.assertEqual(
            result.values, (("ALPHA", "2"), ("MID", "3"), ("ZED", "1"))
        )

    def test_merges_layers_with_precedence(self) -> None:
        result = resolve_env([{"A": "top"}, {"A": "bottom", "B": "b"}])
        self.assertEqual(result.as_dict(), {"A": "top", "B": "b"})

    def test_expands_values_across_layers(self) -> None:
        layers = [{"URL": "http://${HOST:-localhost}:${PORT:-80}"}, {"HOST": "example"}]
        self.assertEqual(resolve_env(layers).as_dict(), {"URL": "http://example:80", "HOST": "example"})

    def test_missing_reference_in_any_value_raises(self) -> None:
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env([{"A": "${B}"}])
        self.assertEqual(ctx.exception.key, "B")
        self.assertEqual(ctx.exception.path, ("A",))

    def test_cycle_in_any_value_raises(self) -> None:
        with self.assertRaises(CycleError):
            resolve_env([{"A": "${B}", "B": "${A}", "C": "ok"}])

    def test_error_order_is_deterministic(self) -> None:
        layers = [{"Z": "${MISSING_Z}", "A": "${MISSING_A}"}]
        with self.assertRaises(MissingKeyError) as ctx:
            resolve_env(layers)
        self.assertEqual(ctx.exception.key, "MISSING_A")

    def test_result_is_frozen(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_layers_are_not_mutated(self) -> None:
        layer = {"A": "${B:-x}", "B": "y"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B:-x}", "B": "y"})

    def test_deterministic_across_calls(self) -> None:
        layers = [{"B": "${A:-1}", "A": "x", "C": "$$"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_type_checks_apply(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_env([{"A": None}])  # type: ignore[dict-item]
        with self.assertRaises(EnvResolveError):
            resolve_env([{"not valid": "x"}])


class TestResolvedEnvValidation(unittest.TestCase):
    def test_accepts_sorted_pairs(self) -> None:
        self.assertEqual(ResolvedEnv((("A", "1"), ("B", "2"))).as_dict(), {"A": "1", "B": "2"})

    def test_rejects_list_of_pairs(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv([("A", "1")])  # type: ignore[arg-type]

    def test_rejects_non_pair_item(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", "1", "x"),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ResolvedEnv(("A",))  # type: ignore[arg-type]

    def test_rejects_non_string_parts(self) -> None:
        with self.assertRaises(TypeError):
            ResolvedEnv(((1, "1"),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ResolvedEnv((("A", None),))  # type: ignore[arg-type]

    def test_rejects_unsorted_or_duplicate(self) -> None:
        with self.assertRaises(EnvResolveError):
            ResolvedEnv((("B", "1"), ("A", "2")))
        with self.assertRaises(EnvResolveError):
            ResolvedEnv((("A", "1"), ("A", "2")))

    def test_rejects_invalid_name(self) -> None:
        with self.assertRaises(EnvResolveError):
            ResolvedEnv((("a-b", "1"),))


if __name__ == "__main__":
    unittest.main()
