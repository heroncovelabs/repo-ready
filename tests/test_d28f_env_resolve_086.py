import dataclasses
import unittest

from repo_ready.d28f_env_resolve_086 import (
    EnvCycleError,
    EnvResolution,
    EnvResolveError,
    EnvTemplateError,
    MissingReference,
    MissingVariableError,
    resolve_env,
)


def values(*layers: dict) -> dict:
    return dict(resolve_env(list(layers)).values)


class TestHappyPath(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        self.assertEqual(values({"A": "1", "B": "two"}), {"A": "1", "B": "two"})

    def test_reference_and_chain(self) -> None:
        env = {"HOST": "db", "PORT": "5432", "ADDR": "${HOST}:${PORT}", "URL": "pg://${ADDR}/x"}
        self.assertEqual(values(env)["URL"], "pg://db:5432/x")

    def test_later_layers_override_earlier(self) -> None:
        base = {"NAME": "base", "GREETING": "hi ${NAME}"}
        override = {"NAME": "prod"}
        self.assertEqual(values(base, override), {"GREETING": "hi prod", "NAME": "prod"})

    def test_reference_across_layers(self) -> None:
        self.assertEqual(values({"A": "${B}"}, {"B": "b"})["A"], "b")

    def test_default_used_when_unset(self) -> None:
        self.assertEqual(values({"A": "${MISSING:-fallback}"})["A"], "fallback")

    def test_default_used_when_empty(self) -> None:
        self.assertEqual(values({"E": "", "A": "${E:-fallback}"})["A"], "fallback")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(values({"S": "set", "A": "${S:-fallback}"})["A"], "set")

    def test_empty_default(self) -> None:
        result = resolve_env([{"A": "x${MISSING:-}y"}])
        self.assertEqual(result.values["A"], "xy")
        self.assertTrue(result.ok)

    def test_nested_default(self) -> None:
        env = {"B": "bee", "A": "${X:-${Y:-${B}}}"}
        self.assertEqual(values(env)["A"], "bee")

    def test_default_with_literal_text(self) -> None:
        self.assertEqual(values({"A": "${X:-a:b-c d}"})["A"], "a:b-c d")

    def test_dollar_escape_and_bare_dollar(self) -> None:
        env = {"A": "$$5 costs $5", "B": "$${A}", "C": "end$"}
        self.assertEqual(values(env), {"A": "$5 costs $5", "B": "${A}", "C": "end$"})

    def test_escaped_text_is_not_reexpanded(self) -> None:
        self.assertEqual(values({"A": "$${B}", "B": "x", "C": "${A}"})["C"], "${B}")

    def test_lone_closing_brace_is_literal(self) -> None:
        self.assertEqual(values({"A": "a}b"})["A"], "a}b")


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        result = resolve_env([])
        self.assertEqual(result, EnvResolution({}, ()))
        self.assertTrue(result.ok)

    def test_empty_layers(self) -> None:
        self.assertEqual(values({}, {}), {})

    def test_empty_value(self) -> None:
        self.assertEqual(values({"A": ""}), {"A": ""})

    def test_tuple_of_layers(self) -> None:
        self.assertEqual(dict(resolve_env(({"A": "1"},)).values), {"A": "1"})

    def test_single_character_and_underscore_names(self) -> None:
        env = {"_": "u", "a": "${_}", "A_1": "${a}"}
        self.assertEqual(values(env), {"A_1": "u", "_": "u", "a": "u"})

    def test_names_are_case_sensitive(self) -> None:
        result = resolve_env([{"a": "lower", "B": "${A}"}])
        self.assertEqual(result.missing, (MissingReference("B", "A"),))

    def test_values_sorted_by_key(self) -> None:
        result = resolve_env([{"c": "3", "a": "1"}, {"b": "2"}])
        self.assertEqual(list(result.values), ["a", "b", "c"])

    def test_values_are_read_only(self) -> None:
        result = resolve_env([{"A": "1"}])
        with self.assertRaises(TypeError):
            result.values["A"] = "2"  # type: ignore[index]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]

    def test_inputs_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "b"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "b"})

    def test_deterministic_across_insertion_order(self) -> None:
        a = resolve_env([{"X": "${Q}", "Y": "${P}", "Z": "${Y}"}])
        b = resolve_env([{"Z": "${Y}", "Y": "${P}", "X": "${Q}"}])
        self.assertEqual(a, b)
        self.assertEqual(a.missing, (MissingReference("X", "Q"), MissingReference("Y", "P")))

    def test_long_chain(self) -> None:
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        env["V200"] = "end"
        self.assertEqual(values(env)["V0"], "end")


class TestMissing(unittest.TestCase):
    def test_missing_resolves_to_empty_and_is_reported(self) -> None:
        result = resolve_env([{"A": "x${NOPE}y"}])
        self.assertEqual(result.values["A"], "xy")
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))
        self.assertFalse(result.ok)

    def test_missing_reported_where_referenced_and_deduplicated(self) -> None:
        result = resolve_env([{"A": "${C}", "C": "${M}${M}", "B": "${M}"}])
        self.assertEqual(
            result.missing, (MissingReference("B", "M"), MissingReference("C", "M"))
        )

    def test_empty_but_set_is_not_missing(self) -> None:
        self.assertTrue(resolve_env([{"E": "", "A": "${E}"}]).ok)

    def test_missing_inside_used_default(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "Y"),))

    def test_unused_default_is_not_evaluated(self) -> None:
        self.assertTrue(resolve_env([{"S": "s", "A": "${S:-${NOPE}}"}]).ok)

    def test_strict_raises_with_diagnostics(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            resolve_env([{"B": "${Y}", "A": "${X}"}], strict=True)
        self.assertEqual(
            ctx.exception.missing, (MissingReference("A", "X"), MissingReference("B", "Y"))
        )
        self.assertEqual(str(ctx.exception), "missing variables: A -> X, B -> Y")
        self.assertIsInstance(ctx.exception, EnvResolveError)

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(dict(resolve_env([{"A": "1"}], strict=True).values), {"A": "1"})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_self_reference_with_default_is_still_a_cycle(self) -> None:
        with self.assertRaises(EnvCycleError):
            resolve_env([{"A": "${A:-x}"}])

    def test_two_node_cycle_is_deterministic(self) -> None:
        for env in ({"A": "${B}", "B": "${A}"}, {"B": "${A}", "A": "${B}"}):
            with self.assertRaises(EnvCycleError) as ctx:
                resolve_env([env])
            self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))
            self.assertEqual(str(ctx.exception), "reference cycle: A -> B -> A")

    def test_cycle_excludes_entry_path(self) -> None:
        env = {"A": "${B}", "B": "${C}", "C": "${D}", "D": "${B}"}
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([env])
        self.assertEqual(ctx.exception.cycle, ("B", "C", "D", "B"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_env([{"A": "${X:-${B}}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_override_can_break_cycle(self) -> None:
        self.assertEqual(values({"A": "${B}", "B": "${A}"}, {"B": "b"}), {"A": "b", "B": "b"})

    def test_diamond_is_not_a_cycle(self) -> None:
        env = {"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}
        self.assertEqual(values(env)["A"], "dd")


class TestMalformedTemplates(unittest.TestCase):
    def assert_template_error(self, value: str, offset: int, reason: str) -> None:
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"KEY": value}])
        self.assertEqual(ctx.exception.key, "KEY")
        self.assertEqual(ctx.exception.offset, offset)
        self.assertEqual(str(ctx.exception), f"KEY: {reason} at offset {offset}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_empty_braces(self) -> None:
        self.assert_template_error("ab${}", 4, "expected variable name after '${'")

    def test_invalid_name_start(self) -> None:
        self.assert_template_error("${1A}", 2, "expected variable name after '${'")

    def test_dangling_open(self) -> None:
        self.assert_template_error("x${", 3, "expected variable name after '${'")

    def test_unterminated_name(self) -> None:
        self.assert_template_error("x${NAME", 1, "unterminated '${'")

    def test_unterminated_default(self) -> None:
        self.assert_template_error("${A:-oops", 0, "unterminated '${'")

    def test_unterminated_nested_default(self) -> None:
        self.assert_template_error("${A:-${B:-x}", 0, "unterminated '${'")

    def test_unsupported_operator(self) -> None:
        self.assert_template_error("${A:=x}", 3, "expected '}' or ':-'")

    def test_invalid_character_in_name(self) -> None:
        self.assert_template_error("${A-B}", 3, "expected '}' or ':-'")

    def test_unused_malformed_value_still_rejected(self) -> None:
        with self.assertRaises(EnvTemplateError):
            resolve_env([{"A": "ok", "Z": "${"}])

    def test_overridden_malformed_value_is_ignored(self) -> None:
        self.assertEqual(values({"A": "${"}, {"A": "ok"}), {"A": "ok"})

    def test_message_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvTemplateError) as ctx:
            resolve_env([{"TOKEN": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for bad in ({"A": "1"}, "A=1", b"A=1", None, 3, {"A"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError) as ctx:
                resolve_env(bad)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), "layers must be a sequence of mappings")

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            resolve_env([{}, [("A", "1")]])  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "layer 1 must be a mapping")

    def test_non_string_key(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            resolve_env([{1: "x"}])  # type: ignore[dict-item]
        self.assertEqual(str(ctx.exception), "layer 0 has a non-string key")

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A=", "${A}", "É"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError) as ctx:
                resolve_env([{name: "x"}])
            self.assertEqual(str(ctx.exception), f"layer 0 has invalid variable name {name!r}")

    def test_non_string_value(self) -> None:
        for value in (None, 1, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaises(TypeError) as ctx:
                resolve_env([{"A": "ok"}, {"PORT": value}])  # type: ignore[dict-item]
            self.assertEqual(str(ctx.exception), "layer 1 value for PORT must be a string")


if __name__ == "__main__":
    unittest.main()
