import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_246 import (
    EnvResolution,
    EnvResolveError,
    MissingReference,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"B": "two", "A": "one"}])
        self.assertEqual(result, EnvResolution({"A": "one", "B": "two"}, (), (), ()))
        self.assertTrue(result.ok)

    def test_reference_expansion(self) -> None:
        result = resolve_env([{"HOST": "db", "PORT": "5432", "URL": "${HOST}:${PORT}/x"}])
        self.assertEqual(result.values["URL"], "db:5432/x")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_later_layers_override_earlier(self) -> None:
        base = {"HOST": "localhost", "URL": "http://${HOST}"}
        prod = {"HOST": "example.org"}
        result = resolve_env([base, prod])
        self.assertEqual(result.values["URL"], "http://example.org")

    def test_later_layer_template_replaces_earlier(self) -> None:
        result = resolve_env([{"A": "${MISSING}"}, {"A": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed"})
        self.assertEqual(result.missing, ())

    def test_default_used_when_undefined(self) -> None:
        result = resolve_env([{"PORT": "${APP_PORT:-8080}"}])
        self.assertEqual(result.values["PORT"], "8080")
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "X": "${EMPTY:-fallback}"}])
        self.assertEqual(result.values["X"], "fallback")

    def test_default_ignored_when_defined(self) -> None:
        result = resolve_env([{"P": "1", "X": "${P:-2}"}])
        self.assertEqual(result.values["X"], "1")

    def test_empty_default(self) -> None:
        result = resolve_env([{"X": "a${U:-}b"}])
        self.assertEqual(result.values["X"], "ab")

    def test_nested_default_references(self) -> None:
        result = resolve_env([{"B": "bee", "X": "${A:-${B}}", "Y": "${A:-${C:-deep}}"}])
        self.assertEqual(result.values["X"], "bee")
        self.assertEqual(result.values["Y"], "deep")

    def test_escaped_dollar_and_literal_dollar(self) -> None:
        result = resolve_env([{"A": "x", "X": "$${A} $A cost$ }"}])
        self.assertEqual(result.values["X"], "${A} $A cost$ }")

    def test_expanded_values_are_not_reexpanded(self) -> None:
        result = resolve_env([{"A": "$${B}", "B": "b", "X": "${A}"}])
        self.assertEqual(result.values["X"], "${B}")

    def test_accepts_mapping_proxy_and_tuple(self) -> None:
        result = resolve_env((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.values, {"A": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}, (), (), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]).values, {})

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_single_character_name(self) -> None:
        self.assertEqual(resolve_env([{"_": "u", "x": "${_}"}]).values["x"], "u")

    def test_values_keys_sorted(self) -> None:
        result = resolve_env([{"c": "3", "A": "1", "b": "2"}])
        self.assertEqual(list(result.values), ["A", "b", "c"])

    def test_deterministic_results(self) -> None:
        layers = [{"Z": "${Y}", "Y": "${Z}", "M": "${Q}", "N": "${P}"}]
        reordered = [dict(reversed(list(layers[0].items())))]
        self.assertEqual(resolve_env(layers), resolve_env(reordered))

    def test_long_chain(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        layer["V200"] = "end"
        self.assertEqual(resolve_env([layer]).values["V0"], "end")

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"URL": "${HOST}:${PORT}", "OK": "fine"}])
        self.assertFalse(result.ok)
        self.assertEqual(
            result.missing,
            (MissingReference("URL", "HOST"), MissingReference("URL", "PORT")),
        )
        self.assertEqual(result.unresolved, ("URL",))
        self.assertEqual(result.values, {"OK": "fine"})

    def test_missing_inside_default(self) -> None:
        result = resolve_env([{"X": "${A:-${B}}"}])
        self.assertEqual(result.missing, (MissingReference("X", "B"),))

    def test_dependents_of_failures_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${GONE}", "B": "${A}", "C": "${B:-ok}"}])
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.missing, (MissingReference("A", "GONE"),))

    def test_self_reference_is_cycle(self) -> None:
        result = resolve_env([{"A": "${A:-x}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_cycle_detection(self) -> None:
        result = resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}", "D": "${A}", "E": "e"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(result.values, {"E": "e"})
        self.assertEqual(result.missing, ())

    def test_multiple_cycles_sorted(self) -> None:
        result = resolve_env([{"Y": "${X}", "X": "${Y}", "B": "${A}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))

    def test_cycle_and_missing_together(self) -> None:
        result = resolve_env([{"A": "${B}${NOPE}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))

    def test_default_not_followed_when_defined(self) -> None:
        result = resolve_env([{"A": "a", "X": "${A:-${MISSING}}"}])
        self.assertEqual(result.values["X"], "a")
        self.assertEqual(result.missing, ())

    def test_require_returns_values(self) -> None:
        values = resolve_env([{"A": "1"}]).require()
        self.assertEqual(values, {"A": "1"})

    def test_require_reports_all_problems(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}", "C": "${GONE}"}])
        with self.assertRaises(EnvResolveError) as ctx:
            result.require()
        self.assertEqual(
            str(ctx.exception),
            "unresolved variables: A, B, C; missing references: C -> GONE; "
            "cycles: A -> B -> A",
        )


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_not_sequence(self) -> None:
        self.assert_invalid({"A": "1"}, "layers must be a sequence of mappings")
        self.assert_invalid(None, "layers must be a sequence of mappings")

    def test_layers_string(self) -> None:
        self.assert_invalid("A=1", "layers must be a sequence of mappings")

    def test_layer_not_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layer 1 is not a mapping")

    def test_invalid_names(self) -> None:
        for key in ("", "1A", "A-B", "A B", 3):
            with self.subTest(key=key):
                self.assert_invalid(
                    [{key: "v"}], f"layer 0 has an invalid variable name: {key!r}"
                )

    def test_non_string_value(self) -> None:
        self.assert_invalid([{"A": 1}], "layer 0 value for A is not a string")
        self.assert_invalid([{"A": None}], "layer 0 value for A is not a string")

    def test_malformed_templates(self) -> None:
        cases = {
            "${": "invalid reference at offset 0",
            "x${}": "invalid reference at offset 1",
            "${1A}": "invalid reference at offset 0",
            "${A": "malformed reference to A",
            "${A-b}": "malformed reference to A",
            "${A:-b": "unterminated reference",
            "${A:-${B}": "unterminated reference",
        }
        for template, detail in cases.items():
            with self.subTest(template=template):
                self.assert_invalid([{"K": template}], f"layer 0 value for K: {detail}")

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2${"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"PASSWORD": secret}])
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
