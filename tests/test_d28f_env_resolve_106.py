import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_106 import (
    EnvResolveError,
    MissingReference,
    ResolveResult,
    resolve_env,
)


class TestHappyPath(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for layers in ([], (), [{}], [{}, {}]):
            with self.subTest(layers=layers):
                result = resolve_env(layers)
                self.assertEqual(result, ResolveResult({}, (), (), ()))
                self.assertTrue(result.ok)

    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"A": "1", "B": "", "C": "no refs } here"}])
        self.assertEqual(result.values, {"A": "1", "B": "", "C": "no refs } here"})

    def test_later_layers_override_earlier(self) -> None:
        layers = [{"HOST": "localhost", "PORT": "80"}, {"PORT": "8080"}, {"DEBUG": "1"}]
        result = resolve_env(layers)
        self.assertEqual(result.values, {"DEBUG": "1", "HOST": "localhost", "PORT": "8080"})

    def test_references_resolve_across_layers(self) -> None:
        layers = [
            {"URL": "http://${HOST}:${PORT}/", "HOST": "localhost"},
            {"HOST": "example.org", "PORT": "443"},
        ]
        self.assertEqual(resolve_env(layers).values["URL"], "http://example.org:443/")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_when_unset(self) -> None:
        result = resolve_env([{"LEVEL": "${LOG_LEVEL:-info}"}])
        self.assertEqual(result.values, {"LEVEL": "info"})
        self.assertEqual(result.missing, ())

    def test_default_when_empty(self) -> None:
        result = resolve_env([{"LOG_LEVEL": "", "LEVEL": "${LOG_LEVEL:-info}"}])
        self.assertEqual(result.values["LEVEL"], "info")

    def test_default_ignored_when_set(self) -> None:
        result = resolve_env([{"LOG_LEVEL": "debug", "LEVEL": "${LOG_LEVEL:-info}"}])
        self.assertEqual(result.values["LEVEL"], "debug")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "x${UNSET:-}y"}]).values, {"A": "xy"})

    def test_nested_default_references(self) -> None:
        layers = [{"FALLBACK": "fb", "A": "${P:-${Q:-${FALLBACK}}}", "B": "${P:-[${FALLBACK}]}"}]
        result = resolve_env(layers)
        self.assertEqual(result.values["A"], "fb")
        self.assertEqual(result.values["B"], "[fb]")

    def test_default_not_expanded_when_unused(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-${MISSING}}"}])
        self.assertEqual(result.values["A"], "v")
        self.assertTrue(result.ok)

    def test_dollar_escapes_and_literals(self) -> None:
        layers = [{"A": "$${NOT_A_REF}", "B": "cost: $5", "C": "end$", "D": "$$$$"}]
        result = resolve_env(layers)
        self.assertEqual(
            result.values, {"A": "${NOT_A_REF}", "B": "cost: $5", "C": "end$", "D": "$$"}
        )

    def test_accepts_any_mapping_and_sequence(self) -> None:
        result = resolve_env((MappingProxyType({"A": "${B}"}), MappingProxyType({"B": "b"})))
        self.assertEqual(result.values, {"A": "b", "B": "b"})

    def test_values_are_sorted_by_name(self) -> None:
        result = resolve_env([{"z": "1", "B": "2", "_a": "3", "a": "${z}"}])
        self.assertEqual(list(result.values), ["B", "_a", "a", "z"])

    def test_raise_for_issues_noop_when_ok(self) -> None:
        resolve_env([{"A": "1"}]).raise_for_issues()

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"A": "${NOPE}", "B": "ok"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"B": "ok"})
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))
        self.assertEqual(result.cycles, ())
        self.assertEqual(result.unresolved, ("A",))

    def test_all_missing_references_in_one_value_are_reported(self) -> None:
        result = resolve_env([{"A": "${Y}${X}${Y}"}])
        self.assertEqual(
            result.missing, (MissingReference("A", "X"), MissingReference("A", "Y"))
        )

    def test_missing_inside_used_default(self) -> None:
        result = resolve_env([{"A": "${UNSET:-${ALSO_UNSET}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "ALSO_UNSET"),))

    def test_dependents_of_unresolved_names_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "D": "${A:-fallback}", "E": "e"}])
        self.assertEqual(result.values, {"E": "e"})
        self.assertEqual(result.missing, (MissingReference("B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "D"))

    def test_self_reference_is_a_cycle(self) -> None:
        result = resolve_env([{"PATH": "/bin"}, {"PATH": "${PATH}:/opt/bin"}])
        self.assertEqual(result.cycles, (("PATH",),))
        self.assertEqual(result.unresolved, ("PATH",))
        self.assertEqual(result.missing, ())

    def test_cycle_is_canonical_regardless_of_entry_point(self) -> None:
        for layer in (
            {"A": "${B}", "B": "${C}", "C": "${A}"},
            {"C": "${A}", "B": "${C}", "A": "${B}"},
        ):
            with self.subTest(layer=layer):
                result = resolve_env([layer])
                self.assertEqual(result.cycles, (("A", "B", "C"),))
                self.assertEqual(result.unresolved, ("A", "B", "C"))

    def test_cycle_order_follows_references(self) -> None:
        result = resolve_env([{"A": "${C}", "C": "${B}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "C", "B"),))

    def test_cycle_through_used_default(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "${EMPTY:-${A}}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.values, {"EMPTY": ""})

    def test_multiple_cycles_and_tail(self) -> None:
        layer = {"X": "${Y}", "Y": "${X}", "B": "${A}", "A": "${B}", "T": "${A}", "OK": "1"}
        result = resolve_env([layer])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))
        self.assertEqual(result.unresolved, ("A", "B", "T", "X", "Y"))
        self.assertEqual(result.values, {"OK": "1"})

    def test_raise_for_issues_message(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}", "C": "${MISSING}"}])
        with self.assertRaises(EnvResolveError) as ctx:
            result.raise_for_issues()
        self.assertEqual(
            str(ctx.exception),
            "unresolved environment: C references undefined MISSING; cycle A -> B -> A",
        )

    def test_deterministic_results(self) -> None:
        names = [f"V{i:02d}" for i in range(30)]
        forward = {name: f"${{{names[(i + 1) % 30]}}}" for i, name in enumerate(names)}
        forward["W"] = "${GONE}${V05}"
        backward = dict(reversed(list(forward.items())))
        first = resolve_env([forward])
        self.assertEqual(first, resolve_env([backward]))
        self.assertEqual(first.cycles, (tuple(names),))
        self.assertEqual(first.missing, (MissingReference("W", "GONE"),))


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_not_a_sequence(self) -> None:
        for layers in (None, {"A": "1"}, "A=1", b"A=1", 5, {"A", "B"}):
            with self.subTest(layers=layers):
                self.assert_invalid(layers, "layers must be a sequence of mappings")

    def test_layer_not_a_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layers[1] must be a mapping, got list")
        self.assert_invalid([None], "layers[0] must be a mapping, got NoneType")

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", "é", 3, None):
            with self.subTest(name=name):
                self.assert_invalid(
                    [{"OK": "1"}, {name: "x"}], f"layers[1] has invalid variable name {name!r}"
                )

    def test_non_string_values(self) -> None:
        for value, type_name in ((1, "int"), (None, "NoneType"), (b"x", "bytes")):
            with self.subTest(value=value):
                self.assert_invalid(
                    [{"A": value}], f"layers[0] key 'A' must be a str, got {type_name}"
                )

    def test_malformed_templates(self) -> None:
        cases = [
            ("${}", "invalid variable name at offset 2"),
            ("x${1A}", "invalid variable name at offset 3"),
            ("${A", "unterminated '${' at offset 0"),
            ("ab${A:-x", "unterminated '${' at offset 2"),
            ("${A:-${B}", "unterminated '${' at offset 0"),
            ("${A-x}", "unsupported syntax at offset 3"),
            ("${A:?err}", "unsupported syntax at offset 3"),
            ("${A B}", "unsupported syntax at offset 3"),
        ]
        for template, detail in cases:
            with self.subTest(template=template):
                self.assert_invalid([{}, {"K": template}], f"layers[1] key 'K': {detail}")

    def test_malformed_template_reported_even_if_overridden_value_was_fine(self) -> None:
        self.assert_invalid(
            [{"K": "ok"}, {"K": "${"}], "layers[1] key 'K': invalid variable name at offset 2"
        )

    def test_overridden_malformed_template_is_ignored(self) -> None:
        self.assertEqual(resolve_env([{"K": "${"}, {"K": "ok"}]).values, {"K": "ok"})

    def test_errors_do_not_leak_values(self) -> None:
        secret = "hunter2"
        for layers in ([{"TOKEN": f"{secret}${{"}], [{"TOKEN": f"${{A:-{secret}"}]):
            with self.subTest(layers=layers):
                with self.assertRaises(EnvResolveError) as ctx:
                    resolve_env(layers)
                self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
