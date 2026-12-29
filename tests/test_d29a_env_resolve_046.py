import unittest

from repo_ready.d29a_env_resolve_046 import (
    MAX_REFERENCE_DEPTH,
    MAX_TEMPLATE_NESTING,
    CyclicReferenceError,
    EnvResolution,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    TemplateSyntaxError,
    resolve_env,
    resolve_template,
)


class TestResolveTemplateHappyPaths(unittest.TestCase):
    def test_plain_reference(self) -> None:
        self.assertEqual(resolve_template("${A}", [{"A": "1"}]), "1")

    def test_literal_text_is_kept(self) -> None:
        self.assertEqual(resolve_template("x-${A}-y", [{"A": "1"}]), "x-1-y")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", []), "fallback")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": "set"}]), "set")

    def test_empty_value_uses_default_like_posix(self) -> None:
        self.assertEqual(resolve_template("${A:-fallback}", [{"A": ""}]), "fallback")

    def test_plain_reference_to_empty_value_is_empty(self) -> None:
        self.assertEqual(resolve_template("[${A}]", [{"A": ""}]), "[]")

    def test_empty_default_is_allowed(self) -> None:
        self.assertEqual(resolve_template("[${A:-}]", []), "[]")

    def test_default_may_reference_other_variable(self) -> None:
        self.assertEqual(resolve_template("${A:-${B}}", [{"B": "bee"}]), "bee")

    def test_nested_defaults(self) -> None:
        self.assertEqual(resolve_template("${A:-${B:-${C:-deep}}}", []), "deep")

    def test_default_containing_literal_dollar(self) -> None:
        self.assertEqual(resolve_template("${A:-$$5}", []), "$5")

    def test_empty_template_resolves_to_empty(self) -> None:
        self.assertEqual(resolve_template("", []), "")

    def test_empty_template_with_layers(self) -> None:
        self.assertEqual(resolve_template("", [{"A": "1"}]), "")


class TestLiteralsAndEscapes(unittest.TestCase):
    def test_double_dollar_is_literal_dollar(self) -> None:
        self.assertEqual(resolve_template("$$HOME", []), "$HOME")

    def test_dollar_before_other_char_is_literal(self) -> None:
        self.assertEqual(resolve_template("cost $5 $", []), "cost $5 $")

    def test_brace_outside_reference_is_literal(self) -> None:
        self.assertEqual(resolve_template("a}b", []), "a}b")

    def test_escaped_reference_is_not_expanded(self) -> None:
        self.assertEqual(resolve_template("$${A}", [{"A": "1"}]), "${A}")


class TestResolveEnv(unittest.TestCase):
    def test_empty_layers_give_empty_resolution(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution(()))

    def test_empty_layer_mappings_are_allowed(self) -> None:
        self.assertEqual(resolve_env([{}, {}]).as_dict(), {})

    def test_values_sorted_by_name(self) -> None:
        result = resolve_env([{"ZED": "z", "ALPHA": "a", "MID": "m"}])
        self.assertEqual(result.values, (("ALPHA", "a"), ("MID", "m"), ("ZED", "z")))

    def test_first_layer_wins(self) -> None:
        result = resolve_env([{"A": "top"}, {"A": "bottom", "B": "b"}])
        self.assertEqual(result.as_dict(), {"A": "top", "B": "b"})

    def test_values_resolved_across_layers(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}:${PORT:-80}"}, {"HOST": "h"}])
        self.assertEqual(result.as_dict(), {"URL": "http://h:80", "HOST": "h"})

    def test_chain_of_references(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "end"}])
        self.assertEqual(result.as_dict(), {"A": "end", "B": "end", "C": "end"})

    def test_memoised_shared_reference(self) -> None:
        result = resolve_env([{"A": "${S}${S}", "S": "x"}])
        self.assertEqual(result.as_dict()["A"], "xx")

    def test_layers_are_not_mutated(self) -> None:
        layer = {"A": "1"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "1"})

    def test_result_is_frozen(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(AttributeError):
            result.values = ()  # type: ignore[misc]

    def test_deterministic_across_calls(self) -> None:
        layers = [{"B": "${A}", "A": "x"}, {"C": "${B:-q}"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_missing_default_in_key_is_not_missing(self) -> None:
        self.assertEqual(resolve_env([{"A": "${NOPE:-ok}"}]).as_dict(), {"A": "ok"})

    def test_layers_may_be_tuple(self) -> None:
        self.assertEqual(resolve_env(({"A": "1"},)).as_dict(), {"A": "1"})


class TestMissingDiagnostics(unittest.TestCase):
    def test_missing_reference_raises(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${NOPE}"}])
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "NOPE"),))

    def test_missing_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_env([{"A": "${NOPE}"}])

    def test_message_names_variable_and_key(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${NOPE}"}])
        self.assertIn("NOPE", str(ctx.exception))
        self.assertIn("in A", str(ctx.exception))

    def test_all_missing_collected_sorted_and_deduplicated(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"Z": "${Q}${B}", "A": "${Q}"}])
        self.assertEqual(
            ctx.exception.missing,
            (MissingReference("A", "Q"), MissingReference("Z", "B"), MissingReference("Z", "Q")),
        )

    def test_missing_in_template_has_no_key(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${NOPE}", [])
        self.assertEqual(ctx.exception.missing, (MissingReference(None, "NOPE"),))
        self.assertIn("in template", str(ctx.exception))

    def test_missing_reported_once_when_referenced_by_several_keys(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"A": "${Q}", "B": "${A}"}])
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "Q"),))

    def test_missing_default_in_template_is_not_reported(self) -> None:
        self.assertEqual(resolve_template("${NOPE:-x}", []), "x")

    def test_missing_reference_in_default_branch_is_reported(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_template("${A:-${B}}", [])
        self.assertEqual(ctx.exception.missing, (MissingReference(None, "B"),))


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_two_key_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${B}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_cycle_reached_from_outside_reports_only_the_loop(self) -> None:
        with self.assertRaises(CyclicReferenceError) as ctx:
            resolve_env([{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "B"))

    def test_self_reference_via_default_is_cycle(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_env([{"A": "${A:-x}"}])

    def test_cycle_in_direct_template(self) -> None:
        with self.assertRaises(CyclicReferenceError):
            resolve_template("${A}", [{"A": "${A}"}])

    def test_cycle_error_is_value_error(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "${A}"}])

    def test_long_acyclic_chain_within_limit_resolves(self) -> None:
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(20)} | {"V20": "end"}]
        self.assertEqual(resolve_env(layers).as_dict()["V0"], "end")

    def test_chain_beyond_depth_limit_is_rejected(self) -> None:
        count = MAX_REFERENCE_DEPTH + 5
        layers = [{f"V{i}": f"${{V{i + 1}}}" for i in range(count)} | {f"V{count}": "end"}]
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)
        self.assertNotIsInstance(ctx.exception, CyclicReferenceError)


class TestSyntaxErrors(unittest.TestCase):
    def test_unterminated_reference(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve_template("${A", [])
        self.assertEqual(ctx.exception.position, 3)

    def test_unterminated_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-x", [])

    def test_empty_reference_name(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${}", [])

    def test_name_starting_with_digit(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${1A}", [])

    def test_malformed_reference_operator(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A-x}", [])

    def test_unterminated_reference_inside_default(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_template("${A:-${B}", [])

    def test_nesting_limit(self) -> None:
        depth = MAX_TEMPLATE_NESTING + 1
        template = "${A:-" * depth + "x" + "}" * depth
        with self.assertRaises(TemplateSyntaxError):
            resolve_template(template, [])

    def test_nesting_at_limit_is_allowed(self) -> None:
        depth = MAX_TEMPLATE_NESTING - 1
        template = "${A:-" * depth + "x" + "}" * depth
        self.assertEqual(resolve_template(template, []), "x")

    def test_syntax_error_in_layer_value_is_reported(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            resolve_env([{"A": "${B"}])

    def test_syntax_error_is_value_error_and_not_missing(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"A": "${"}])
        self.assertNotIsInstance(ctx.exception, MissingVariableError)


class TestInvalidInputTypes(unittest.TestCase):
    def test_template_must_be_str(self) -> None:
        for bad in (None, b"${A}", 1, ["${A}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_template(bad, [])  # type: ignore[arg-type]

    def test_layers_must_be_sequence_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env({"A": "1"})  # type: ignore[arg-type]

    def test_layers_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            resolve_template("", None)  # type: ignore[arg-type]

    def test_layers_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            resolve_env("A=1")  # type: ignore[arg-type]

    def test_layers_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("", b"A")  # type: ignore[arg-type]

    def test_each_layer_must_be_mapping(self) -> None:
        for bad in ([("A", "1")], None, "A=1", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([bad])  # type: ignore[list-item]

    def test_name_must_be_str(self) -> None:
        for bad in (1, None, b"A", ("A",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{bad: "1"}])  # type: ignore[dict-item]

    def test_value_must_be_str(self) -> None:
        for bad in (None, 1, 1.5, True, ["x"], {"x": "y"}, b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_env([{"A": bad}])  # type: ignore[dict-item]

    def test_list_valued_entry_does_not_crash_on_membership(self) -> None:
        with self.assertRaises(TypeError):
            resolve_template("", [{"A": ["x"]}])  # type: ignore[dict-item]


class TestInvalidNames(unittest.TestCase):
    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"": "1"}])

    def test_name_with_space_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A B": "1"}])

    def test_name_starting_with_digit_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"1A": "1"}])

    def test_name_with_newline_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A\n": "1"}])

    def test_name_with_non_ascii_digit_rejected(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A\u0662": "1"}])

    def test_error_message_does_not_include_value(self) -> None:
        secret_like = "v" + "al" * 4
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"A B": secret_like}])
        self.assertNotIn(secret_like, str(ctx.exception))


class TestEnvResolutionDataclass(unittest.TestCase):
    def test_as_dict_round_trip(self) -> None:
        self.assertEqual(EnvResolution((("A", "1"), ("B", "2"))).as_dict(), {"A": "1", "B": "2"})

    def test_equality(self) -> None:
        self.assertEqual(EnvResolution((("A", "1"),)), EnvResolution((("A", "1"),)))

    def test_missing_reference_equality(self) -> None:
        self.assertEqual(MissingReference("A", "B"), MissingReference("A", "B"))
        self.assertNotEqual(MissingReference("A", "B"), MissingReference(None, "B"))


if __name__ == "__main__":
    unittest.main()
