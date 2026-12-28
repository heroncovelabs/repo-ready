import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_206 import (
    EnvResolution,
    EnvResolveError,
    MissingReference,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        result = resolve_env([{"B": "2", "A": "1"}])
        self.assertEqual(result, EnvResolution({"A": "1", "B": "2"}, (), (), ()))
        self.assertTrue(result.ok)

    def test_later_layers_override(self) -> None:
        result = resolve_env([{"HOST": "localhost", "PORT": "80"}, {"PORT": "8080"}])
        self.assertEqual(result.values, {"HOST": "localhost", "PORT": "8080"})

    def test_references_across_layers(self) -> None:
        layers = [
            {"HOST": "localhost", "URL": "http://${HOST}:${PORT}/"},
            {"PORT": "8080", "HOST": "example.test"},
        ]
        self.assertEqual(resolve_env(layers).values["URL"], "http://example.test:8080/")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_unset(self) -> None:
        result = resolve_env([{"LEVEL": "${LOG_LEVEL:-info}"}])
        self.assertEqual(result.values, {"LEVEL": "info"})
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-fallback}"}])
        self.assertEqual(result.values["X"], "fallback")

    def test_default_ignored_when_set(self) -> None:
        result = resolve_env([{"LEVEL": "debug", "X": "${LEVEL:-info}"}])
        self.assertEqual(result.values["X"], "debug")

    def test_nested_default(self) -> None:
        result = resolve_env([{"B": "b", "X": "${A:-${B:-z}/x}"}])
        self.assertEqual(result.values["X"], "b/x")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"X": "[${A:-}]"}]).values["X"], "[]")

    def test_dollar_escape_and_literal_dollar(self) -> None:
        result = resolve_env([{"A": "1", "X": "$${A} costs $5 ${A}$"}])
        self.assertEqual(result.values["X"], "${A} costs $5 1$")

    def test_default_containing_braces_and_escape(self) -> None:
        result = resolve_env([{"X": "${A:-{x$$}y}"}])
        self.assertEqual(result.values["X"], "{x$y}")

    def test_accepts_tuple_and_mapping_proxy(self) -> None:
        result = resolve_env((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.values, {"A": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}, (), (), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]), EnvResolution({}, (), (), ()))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_unset_and_empty_without_default(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "<${EMPTY}>"}])
        self.assertEqual(result.values["X"], "<>")

    def test_values_sorted(self) -> None:
        result = resolve_env([{"c": "3", "_a": "1", "B": "2"}])
        self.assertEqual(list(result.values), ["B", "_a", "c"])

    def test_long_chain(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(150)}
        layer["V150"] = "end"
        result = resolve_env([layer])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["V0"], "end")

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        a = {"A": "${B}", "B": "${A}", "C": "${MISSING}", "D": "${C}${Y}"}
        b = dict(reversed(list(a.items())))
        self.assertEqual(resolve_env([a]), resolve_env([b]))

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.cycles = ()  # type: ignore[misc]


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"URL": "${HOST}:${PORT}", "PORT": "1"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"PORT": "1"})
        self.assertEqual(result.unresolved, ("URL",))
        self.assertEqual(result.missing, (MissingReference("URL", "HOST"),))

    def test_all_missing_references_reported_sorted(self) -> None:
        result = resolve_env([{"B": "${Z}${Y}${Z}", "A": "${X}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("A", "X"),
                MissingReference("B", "Y"),
                MissingReference("B", "Z"),
            ),
        )

    def test_missing_inside_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("X", "B"),))
        self.assertEqual(result.unresolved, ("X",))

    def test_failure_propagates_to_dependents(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${GONE}", "C": "ok"}])
        self.assertEqual(result.values, {"C": "ok"})
        self.assertEqual(result.unresolved, ("A", "B"))
        self.assertEqual(result.missing, (MissingReference("B", "GONE"),))

    def test_self_reference_cycle(self) -> None:
        result = resolve_env([{"A": "x${A}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_cycle_rotated_to_smallest_name(self) -> None:
        result = resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, {})

    def test_cycle_through_default(self) -> None:
        result = resolve_env([{"A": "${UNSET:-${B}}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))

    def test_default_not_used_for_cyclic_variable(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}", "X": "${A:-d}"}])
        self.assertEqual(result.unresolved, ("A", "B", "X"))

    def test_unevaluated_default_does_not_create_cycle(self) -> None:
        result = resolve_env([{"A": "set", "B": "${A:-${B}}"}])
        self.assertEqual(result.values, {"A": "set", "B": "set"})
        self.assertEqual(result.cycles, ())

    def test_multiple_cycles_and_dependents(self) -> None:
        layer = {"A": "${B}", "B": "${A}", "X": "${Y}", "Y": "${X}", "D": "${A}", "E": "e"}
        result = resolve_env([layer])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))
        self.assertEqual(result.unresolved, ("A", "B", "D", "X", "Y"))
        self.assertEqual(result.values, {"E": "e"})

    def test_override_breaks_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "b"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values, {"A": "b", "B": "b"})


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_not_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A=1", b"A=1", 3):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, "layers must be a sequence of mappings")

    def test_layer_not_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layer 1 must be a mapping")

    def test_invalid_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", 5):
            with self.subTest(bad=bad):
                self.assert_invalid([{bad: "x"}], "layer 0 has an invalid variable name")

    def test_non_string_value(self) -> None:
        for bad in (None, 1, b"x", ["x"]):
            with self.subTest(bad=bad):
                self.assert_invalid([{"A": bad}], "layer 0 key 'A' must have a string value")

    def test_malformed_templates(self) -> None:
        cases = {
            "${": "unterminated '${'",
            "${A": "unterminated '${'",
            "${A:-x": "unterminated '${'",
            "${A:-${B}": "unterminated '${'",
            "${}": "invalid variable name in '${...}'",
            "${1A}": "invalid variable name in '${...}'",
            "${A-x}": "unsupported expansion syntax; expected '}' or ':-'",
            "${A:+x}": "unsupported expansion syntax; expected '}' or ':-'",
        }
        for template, reason in cases.items():
            with self.subTest(template=template):
                self.assert_invalid([{}, {"K": template}], f"layer 1 key 'K': {reason}")

    def test_malformed_overridden_value_still_rejected(self) -> None:
        self.assert_invalid([{"K": "${"}, {"K": "ok"}], "layer 0 key 'K': unterminated '${'")

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"TOKEN": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
