import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_246 import (
    EnvResolveError,
    MissingReference,
    ResolveResult,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"B": "two", "A": "one"}])
        self.assertEqual(result, ResolveResult((("A", "one"), ("B", "two")), ()))
        self.assertTrue(result.ok)

    def test_reference_chain(self) -> None:
        env = {"URL": "${HOST}:${PORT}", "HOST": "${NAME}.local", "NAME": "db", "PORT": "5432"}
        result = resolve_env([env])
        self.assertEqual(result.as_dict()["URL"], "db.local:5432")

    def test_later_layers_override_earlier(self) -> None:
        base = {"HOST": "localhost", "PORT": "80", "URL": "${HOST}:${PORT}"}
        override = {"PORT": "8080"}
        self.assertEqual(resolve_env([base, override]).as_dict()["URL"], "localhost:8080")

    def test_override_applies_regardless_of_reference_layer(self) -> None:
        result = resolve_env([{"A": "${B}"}, {"B": "late"}])
        self.assertEqual(result.as_dict(), {"A": "late", "B": "late"})

    def test_default_used_when_undefined(self) -> None:
        result = resolve_env([{"PORT": "${APP_PORT:-8000}"}])
        self.assertEqual(result.as_dict(), {"PORT": "8000"})
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-fallback}"}])
        self.assertEqual(result.as_dict()["X"], "fallback")

    def test_default_ignored_when_set(self) -> None:
        self.assertEqual(resolve_env([{"A": "set", "X": "${A:-unused}"}]).as_dict()["X"], "set")

    def test_empty_default(self) -> None:
        result = resolve_env([{"X": "[${NOPE:-}]"}])
        self.assertEqual(result.as_dict()["X"], "[]")
        self.assertEqual(result.missing, ())

    def test_nested_default(self) -> None:
        result = resolve_env([{"B": "b", "X": "${A:-${B}-x}", "Y": "${A:-${C:-deep}}"}])
        self.assertEqual(result.as_dict()["X"], "b-x")
        self.assertEqual(result.as_dict()["Y"], "deep")

    def test_dollar_escape(self) -> None:
        result = resolve_env([{"PRICE": "$$5", "LIT": "$${A}", "A": "a"}])
        self.assertEqual(result.as_dict()["PRICE"], "$5")
        self.assertEqual(result.as_dict()["LIT"], "${A}")

    def test_default_text_may_contain_colons_and_dashes(self) -> None:
        result = resolve_env([{"X": "${U:-http://h:1/a-b}"}])
        self.assertEqual(result.as_dict()["X"], "http://h:1/a-b")

    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_env([]), ResolveResult((), ()))
        self.assertEqual(resolve_env([{}, {}]), ResolveResult((), ()))
        self.assertEqual(resolve_env(()), ResolveResult((), ()))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": "", "B": "${A}"}]).as_dict(), {"A": "", "B": ""})

    def test_accepts_any_mapping(self) -> None:
        result = resolve_env([MappingProxyType({"A": "1"})])
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_name_boundaries(self) -> None:
        env = {"_": "u", "a": "lower", "A1_b": "mix", "X": "${_}${a}${A1_b}"}
        self.assertEqual(resolve_env([env]).as_dict()["X"], "ulowermix")

    def test_long_chain_does_not_recurse(self) -> None:
        env = {f"V{i}": f"${{V{i + 1}}}" for i in range(5000)}
        env["V5000"] = "end"
        self.assertEqual(resolve_env([env]).as_dict()["V0"], "end")

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]


class TestMissing(unittest.TestCase):
    def test_missing_reference_reported_and_empty(self) -> None:
        result = resolve_env([{"URL": "http://${HOST}/"}])
        self.assertEqual(result.as_dict(), {"URL": "http:///"})
        self.assertEqual(result.missing, (MissingReference("URL", "HOST"),))
        self.assertFalse(result.ok)

    def test_missing_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"Z": "${B}${A}${B}", "A2": "${C}", "Y": "${A}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("A2", "C"),
                MissingReference("Y", "A"),
                MissingReference("Z", "A"),
                MissingReference("Z", "B"),
            ),
        )

    def test_missing_inside_used_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("X", "B"),))

    def test_unused_default_not_reported(self) -> None:
        result = resolve_env([{"A": "a", "X": "${A:-${B}}"}])
        self.assertEqual(result.missing, ())

    def test_defined_empty_is_not_missing(self) -> None:
        self.assertEqual(resolve_env([{"A": "", "B": "${A}"}]).missing, ())

    def test_strict_raises_with_all_missing(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"X": "${B}", "Y": "${A}"}], strict=True)
        self.assertEqual(str(ctx.exception), "undefined variables: X references B, Y references A")

    def test_strict_passes_when_complete(self) -> None:
        self.assertEqual(resolve_env([{"A": "${B:-b}"}], strict=True).as_dict(), {"A": "b"})


class TestCycles(unittest.TestCase):
    def assert_cycle(self, env: dict[str, str], message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([env])
        self.assertEqual(str(ctx.exception), message)

    def test_self_reference(self) -> None:
        self.assert_cycle({"A": "${A}"}, "reference cycle: A -> A")

    def test_two_cycle(self) -> None:
        self.assert_cycle({"B": "${A}", "A": "${B}"}, "reference cycle: A -> B -> A")

    def test_longer_cycle_reported_from_entry_point(self) -> None:
        env = {"START": "${C1}", "C1": "${C2}", "C2": "${C3}", "C3": "${C1}"}
        self.assert_cycle(env, "reference cycle: C1 -> C2 -> C3 -> C1")

    def test_cycle_through_default(self) -> None:
        self.assert_cycle({"A": "${X:-${B}}", "B": "${A}"}, "reference cycle: A -> B -> A")

    def test_cycle_created_by_override_layer(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"A": "${B}", "B": "b"}, {"B": "${A}"}])
        self.assertEqual(str(ctx.exception), "reference cycle: A -> B -> A")

    def test_diamond_is_not_a_cycle(self) -> None:
        env = {"TOP": "${L}${R}", "L": "${BASE}", "R": "${BASE}", "BASE": "x"}
        self.assertEqual(resolve_env([env]).as_dict()["TOP"], "xx")


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_container(self) -> None:
        for layers in ("A=1", b"A=1", {"A": "1"}, None, 3, iter([{}])):
            with self.subTest(layers=layers):
                self.assert_invalid(layers, "layers must be a sequence of mappings")

    def test_strict_must_be_bool(self) -> None:
        for strict in ("no", 0, None):
            with self.subTest(strict=strict):
                with self.assertRaises(EnvResolveError) as ctx:
                    resolve_env([], strict=strict)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), "strict must be a bool")

    def test_layer_not_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layer 1 must be a mapping")
        self.assert_invalid([None], "layer 0 must be a mapping")

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "A.B", "É", 1, None):
            with self.subTest(name=name):
                self.assert_invalid([{name: "x"}], f"layer 0: invalid variable name {name!r}")

    def test_non_string_values(self) -> None:
        for value in (None, 1, b"x", ["x"], True):
            with self.subTest(value=value):
                self.assert_invalid([{"A": value}], "layer 0 variable A: value must be a string")

    def test_malformed_templates(self) -> None:
        cases = {
            "$": "bare '$' at offset 0 (use '$$' for a literal '$')",
            "a$b": "bare '$' at offset 1 (use '$$' for a literal '$')",
            "$(A)": "bare '$' at offset 0 (use '$$' for a literal '$')",
            "$A": "bare '$' at offset 0 (use '$$' for a literal '$')",
            "$$$": "bare '$' at offset 2 (use '$$' for a literal '$')",
            "${": "unterminated '${' at offset 0",
            "x${A": "unterminated '${' at offset 1",
            "${A:-x": "unterminated '${' at offset 0",
            "${A:-${B}": "unterminated '${' at offset 0",
            "${A:-${B:-": "unterminated '${' at offset 5",
            "${}": "invalid variable name in reference at offset 0",
            "${1A}": "invalid variable name in reference at offset 0",
            "${ A}": "invalid variable name in reference at offset 0",
            "${A:-${}}": "invalid variable name in reference at offset 5",
            "${A }": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A\n}": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A-x}": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A:x}": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A:=x}": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A:}": "malformed reference at offset 0 (expected '}' or ':-')",
            "${A.B}": "malformed reference at offset 0 (expected '}' or ':-')",
        }
        for template, detail in cases.items():
            with self.subTest(template=template):
                self.assert_invalid([{"V": template}], f"layer 0 variable V: {detail}")

    def test_overridden_value_still_validated(self) -> None:
        self.assert_invalid([{"A": "${"}, {"A": "ok"}], "layer 0 variable A: unterminated '${' at offset 0")

    def test_error_names_layer_index(self) -> None:
        self.assert_invalid(
            [{"A": "1"}, {}, {"B": "$x"}],
            "layer 2 variable B: bare '$' at offset 0 (use '$$' for a literal '$')",
        )

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"PASSWORD": secret + "$"}])
        self.assertNotIn(secret, str(ctx.exception))

    def test_stray_closing_brace_is_literal(self) -> None:
        self.assertEqual(resolve_env([{"A": "}{"}]).as_dict(), {"A": "}{"})


class TestDeterminism(unittest.TestCase):
    def test_insertion_order_does_not_matter(self) -> None:
        forward = {"A": "${B}${MISSING}", "B": "b", "C": "${Q}"}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(resolve_env([forward]), resolve_env([backward]))

    def test_repeatable(self) -> None:
        layers = [{"X": "${Y:-1}", "Z": "${W}"}, {"Y": "${Z}2"}]
        self.assertEqual(resolve_env(layers), resolve_env(layers))

    def test_inputs_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "b"}
        resolve_env([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "b"})


if __name__ == "__main__":
    unittest.main()
