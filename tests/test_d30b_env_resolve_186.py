import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d30b_env_resolve_186 import (
    MAX_NESTING,
    CycleError,
    EnvInputError,
    EnvResolveError,
    MissingReference,
    MissingVariableError,
    ResolvedEnv,
    ResolvedVariable,
    TemplateSyntaxError,
    resolve_env,
)


def resolve(*layers: dict) -> dict[str, str]:
    return resolve_env(list(layers)).as_dict()


class TestResolve(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), ResolvedEnv(()))
        self.assertEqual(resolve_env(()), ResolvedEnv(()))
        self.assertEqual(resolve({}, {}), {})

    def test_plain_values_and_empty_value(self) -> None:
        self.assertEqual(resolve({"A": "x", "B": ""}), {"A": "x", "B": ""})

    def test_references_are_expanded_transitively(self) -> None:
        env = {"HOST": "db", "PORT": "5432", "ADDR": "${HOST}:${PORT}", "URL": "pg://${ADDR}/"}
        self.assertEqual(resolve(env)["URL"], "pg://db:5432/")

    def test_later_layer_wins_and_records_layer(self) -> None:
        result = resolve_env([{"A": "base", "B": "${A}"}, {"A": "override"}])
        self.assertEqual(
            result.variables,
            (ResolvedVariable("A", "override", 1), ResolvedVariable("B", "override", 0)),
        )

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve({"EMPTY": "", "A": "${MISSING:-one}", "B": "${EMPTY:-two}"})
        self.assertEqual(result, {"A": "one", "B": "two", "EMPTY": ""})

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve({"X": "set", "A": "${X:-unused}"})["A"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve({"A": "[${MISSING:-}]"})["A"], "[]")

    def test_nested_default_template(self) -> None:
        env = {"FALLBACK": "fb", "A": "${MISSING:-${OTHER:-${FALLBACK}}!}"}
        self.assertEqual(resolve(env)["A"], "fb!")

    def test_unused_default_is_not_evaluated(self) -> None:
        self.assertEqual(resolve({"X": "x", "A": "${X:-${MISSING}}"})["A"], "x")

    def test_dollar_escape_and_literal_braces(self) -> None:
        env = {"A": "$$HOME costs $$5 {}", "B": "${MISSING:-$$}", "C": "}{"}
        self.assertEqual(resolve(env), {"A": "$HOME costs $5 {}", "B": "$", "C": "}{"})

    def test_default_may_contain_colon_and_dash(self) -> None:
        self.assertEqual(resolve({"A": "${M:-a:-b-c}"})["A"], "a:-b-c")

    def test_variables_sorted_by_name(self) -> None:
        names = [v.name for v in resolve_env([{"b": "1", "_a": "2", "B": "3", "a1": "4"}]).variables]
        self.assertEqual(names, ["B", "_a", "a1", "b"])

    def test_accepts_read_only_mappings(self) -> None:
        self.assertEqual(resolve_env((MappingProxyType({"A": "1"}),)).as_dict(), {"A": "1"})

    def test_does_not_mutate_inputs(self) -> None:
        layer = {"A": "${B}", "B": "b"}
        resolve(layer)
        self.assertEqual(layer, {"A": "${B}", "B": "b"})

    def test_deterministic_and_frozen(self) -> None:
        layers = [{"Z": "${A}", "A": "1"}, {"M": "${Z}${Z}"}]
        first = resolve_env(layers)
        self.assertEqual(first, resolve_env(layers))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.variables = ()  # type: ignore[misc]

    def test_long_chain(self) -> None:
        last = MAX_NESTING - 1
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(last)}
        env[f"V{last}"] = "end"
        self.assertEqual(resolve(env)["V0"], "end")

    def test_chain_too_deep(self) -> None:
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(MAX_NESTING)}
        env[f"V{MAX_NESTING}"] = "end"
        with self.assertRaises(EnvInputError) as ctx:
            resolve(env)
        self.assertIn(f"nested more than {MAX_NESTING} levels deep", str(ctx.exception))

    def test_deepest_allowed_defaults(self) -> None:
        depth = MAX_NESTING - 1
        template = "${M:-" * depth + "x" + "}" * depth
        self.assertEqual(resolve({"A": template})["A"], "x")


class TestCycles(unittest.TestCase):
    def assert_cycle(self, env: dict, cycle: tuple[str, ...]) -> None:
        with self.assertRaises(CycleError) as ctx:
            resolve(env)
        self.assertEqual(ctx.exception.cycle, cycle)
        self.assertEqual(str(ctx.exception), "reference cycle: " + " -> ".join(cycle))
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "${A}"}, ("A", "A"))

    def test_self_reference_with_default(self) -> None:
        self.assert_cycle({"A": "${A:-x}"}, ("A", "A"))

    def test_two_and_three_variable_cycles(self) -> None:
        self.assert_cycle({"B": "${A}", "A": "${B}"}, ("A", "B", "A"))
        self.assert_cycle({"A": "${B}", "B": "${C}", "C": "x${A}"}, ("A", "B", "C", "A"))

    def test_cycle_reported_from_entry_point(self) -> None:
        self.assert_cycle({"A": "${B}", "B": "${C}", "C": "${B}"}, ("B", "C", "B"))

    def test_cycle_through_used_default(self) -> None:
        self.assert_cycle({"A": "${MISSING:-${B}}", "B": "${A}"}, ("A", "B", "A"))

    def test_cycle_across_layers(self) -> None:
        with self.assertRaises(CycleError):
            resolve({"A": "${B}"}, {"B": "${A}"})

    def test_overridden_cycle_is_gone(self) -> None:
        self.assertEqual(resolve({"A": "${B}", "B": "${A}"}, {"B": "b"}), {"A": "b", "B": "b"})


class TestMissing(unittest.TestCase):
    def test_all_missing_references_reported_sorted(self) -> None:
        env = {"Z": "${NOPE}", "A": "${Y} ${X} ${X}", "OK": "${A:-x}"}
        with self.assertRaises(MissingVariableError) as ctx:
            resolve(env)
        self.assertEqual(
            ctx.exception.missing,
            (
                MissingReference("A", "X"),
                MissingReference("A", "Y"),
                MissingReference("Z", "NOPE"),
            ),
        )
        self.assertEqual(str(ctx.exception), "undefined references: A -> X, A -> Y, Z -> NOPE")
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_missing_inside_used_default(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve({"A": "${M1:-${M2}}"})
        self.assertEqual(ctx.exception.missing, (MissingReference("A", "M2"),))

    def test_empty_defined_value_is_not_missing(self) -> None:
        self.assertEqual(resolve({"E": "", "A": "<${E}>"})["A"], "<>")

    def test_message_does_not_leak_values(self) -> None:
        secret = "hunter2"
        with self.assertRaises(MissingVariableError) as ctx:
            resolve({"TOKEN": secret + "${MISSING}"})
        self.assertNotIn(secret, str(ctx.exception))


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, template: str, offset: int, reason: str) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve({"OK": "fine", "VAR": template})
        self.assertEqual(ctx.exception.variable, "VAR")
        self.assertEqual(ctx.exception.offset, offset)
        self.assertEqual(str(ctx.exception), f"VAR: {reason} at offset {offset}")
        self.assertNotIn(template, str(ctx.exception))

    def test_bare_dollar(self) -> None:
        reason = "'$' must be followed by '{' or '$'"
        self.assert_syntax_error("price $5", 6, reason)
        self.assert_syntax_error("$HOME", 0, reason)
        self.assert_syntax_error("trailing $", 9, reason)
        self.assert_syntax_error("${M:-$x}", 5, reason)

    def test_invalid_reference_names(self) -> None:
        reason = "invalid variable name in reference"
        for template in ("${}", "${1A}", "${-A}", "${:-x}", "${ A}", "ab${"):
            with self.subTest(template=template):
                self.assert_syntax_error(template, template.index("$"), reason)

    def test_unterminated_references(self) -> None:
        for template in ("${A", "x${A:-", "${A:-default", "${A:-${B}", "${A:-${B:-c}"):
            with self.subTest(template=template):
                self.assert_syntax_error(template, template.index("$"), "unterminated reference")

    def test_unsupported_operators(self) -> None:
        reason = "expected '}' or ':-' after variable name"
        for template in ("${A-x}", "${A:x}", "${A:=x}", "${A }", "${A\n}", "${A.B}"):
            with self.subTest(template=template):
                self.assert_syntax_error(template, 0, reason)

    def test_defaults_nested_too_deeply(self) -> None:
        template = "${M:-" * MAX_NESTING + "}" * MAX_NESTING
        self.assert_syntax_error(template, 5 * (MAX_NESTING - 1), "defaults nested too deeply")

    def test_syntax_error_in_unused_layer_value_ignored(self) -> None:
        self.assertEqual(resolve({"A": "$bad"}, {"A": "good"}), {"A": "good"})

    def test_syntax_errors_take_precedence_and_are_ordered(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            resolve({"Z": "$", "B": "${A}", "A": "${"})
        self.assertEqual(ctx.exception.variable, "A")


class TestInputValidation(unittest.TestCase):
    def assert_input_error(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvInputError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_must_be_sequence(self) -> None:
        for layers in ({"A": "1"}, "A=1", b"A=1", None, 3, iter([{}]), {("A", "1")}):
            with self.subTest(layers=layers):
                self.assert_input_error(layers, "layers must be a sequence of mappings")

    def test_layer_must_be_mapping(self) -> None:
        self.assert_input_error([{}, [("A", "1")]], "layer 1 must be a mapping")
        self.assert_input_error([None], "layer 0 must be a mapping")
        self.assert_input_error(["A=1"], "layer 0 must be a mapping")

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "A=", "É", "A.B", 1, None, b"A"):
            with self.subTest(name=name):
                self.assert_input_error(
                    [{"OK": "1"}, {name: "x"}], f"layer 1 has an invalid variable name: {name!r}"
                )

    def test_boundary_names_accepted(self) -> None:
        names = ["_", "a", "Z", "_9", "A" * 300]
        self.assertEqual(sorted(resolve({n: n for n in names})), sorted(names))

    def test_non_string_values(self) -> None:
        for value in (None, 1, b"x", ["x"], 1.5):
            with self.subTest(value=value):
                self.assert_input_error([{"A": value}], "layer 0: value of A must be a string")


if __name__ == "__main__":
    unittest.main()
