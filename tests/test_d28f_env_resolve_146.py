import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_146 import (
    EnvResolveError,
    MissingReference,
    ResolveResult,
    resolve_layers,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values(self) -> None:
        result = resolve_layers([{"B": "2", "A": "1"}])
        self.assertEqual(result, ResolveResult({"A": "1", "B": "2"}, (), (), ()))
        self.assertTrue(result.ok)
        self.assertEqual(list(result.values), ["A", "B"])

    def test_later_layers_override(self) -> None:
        result = resolve_layers([{"HOST": "localhost", "PORT": "80"}, {"PORT": "8080"}])
        self.assertEqual(result.values, {"HOST": "localhost", "PORT": "8080"})

    def test_references_across_layers(self) -> None:
        layers = [
            {"HOST": "db", "URL": "pg://${HOST}:${PORT}/${NAME}"},
            {"PORT": "5432"},
            {"NAME": "app"},
        ]
        self.assertEqual(resolve_layers(layers).values["URL"], "pg://db:5432/app")

    def test_chained_references(self) -> None:
        result = resolve_layers([{"A": "${B}-a", "B": "${C}-b", "C": "c"}])
        self.assertEqual(result.values, {"A": "c-b-a", "B": "c-b", "C": "c"})

    def test_default_used_when_undefined(self) -> None:
        result = resolve_layers([{"LEVEL": "${LOG_LEVEL:-info}"}])
        self.assertEqual(result.values, {"LEVEL": "info"})
        self.assertEqual(result.missing, ())

    def test_default_used_when_empty(self) -> None:
        result = resolve_layers([{"EMPTY": "", "X": "${EMPTY:-fallback}"}])
        self.assertEqual(result.values["X"], "fallback")

    def test_default_ignored_when_defined(self) -> None:
        result = resolve_layers([{"V": "set", "X": "${V:-fallback}"}])
        self.assertEqual(result.values["X"], "set")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_layers([{"X": "[${U:-}]"}]).values["X"], "[]")

    def test_default_with_special_characters(self) -> None:
        result = resolve_layers([{"X": "${U:-a:-b $c {d}"}])
        self.assertEqual(result.values["X"], "a:-b $c {d")

    def test_reference_to_empty_value_without_default(self) -> None:
        self.assertEqual(resolve_layers([{"E": "", "X": "<${E}>"}]).values["X"], "<>")

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve_layers([{"X": "$$HOME cost $5 trailing $", "Y": "$${X}"}])
        self.assertEqual(result.values, {"X": "$HOME cost $5 trailing $", "Y": "${X}"})

    def test_require_returns_copy(self) -> None:
        result = resolve_layers([{"A": "1"}])
        values = result.require()
        values["A"] = "changed"
        self.assertEqual(result.values, {"A": "1"})

    def test_accepts_any_mapping_and_tuple(self) -> None:
        result = resolve_layers((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.values, {"A": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_layers([]), ResolveResult({}, (), (), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_layers([{}, {}]).values, {})

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_layers([{"A": ""}]).values, {"A": ""})

    def test_single_character_names(self) -> None:
        result = resolve_layers([{"_": "u", "a": "${_}${_}"}])
        self.assertEqual(result.values, {"_": "u", "a": "uu"})

    def test_names_are_case_sensitive(self) -> None:
        result = resolve_layers([{"a": "low", "X": "${A:-none}"}])
        self.assertEqual(result.values["X"], "none")

    def test_long_chain_does_not_recurse(self) -> None:
        count = 5000
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(count)}
        layer[f"V{count}"] = "end"
        result = resolve_layers([layer])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["V0"], "end")

    def test_override_can_break_cycle(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}"}, {"B": "b"}])
        self.assertEqual(result.values, {"A": "b", "B": "b"})

    def test_deterministic_across_insertion_order(self) -> None:
        forward = {"C": "${MISSING}", "A": "${B}", "B": "${A}", "D": "${C}", "E": "e"}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(resolve_layers([forward]), resolve_layers([backward]))
        self.assertEqual(list(resolve_layers([backward]).values), ["E"])

    def test_result_is_frozen(self) -> None:
        result = resolve_layers([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.cycles = ()  # type: ignore[misc]


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_layers([{"URL": "${HOST}:${PORT}", "PORT": "1"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, (MissingReference("URL", "HOST"),))
        self.assertEqual(result.unresolved, ("URL",))
        self.assertEqual(result.values, {"PORT": "1"})

    def test_missing_references_sorted_and_deduplicated(self) -> None:
        result = resolve_layers([{"B": "${Z}${Y}${Z}", "A": "${Z}"}])
        self.assertEqual(
            result.missing,
            (MissingReference("A", "Z"), MissingReference("B", "Y"), MissingReference("B", "Z")),
        )

    def test_missing_propagates_to_dependents(self) -> None:
        result = resolve_layers([{"A": "${GONE}", "B": "${A}", "C": "${B:-x}", "D": "d"}])
        self.assertEqual(result.missing, (MissingReference("A", "GONE"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, {"D": "d"})

    def test_self_reference_is_cycle(self) -> None:
        result = resolve_layers([{"A": "${A:-x}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_cycle_rotated_to_smallest_name(self) -> None:
        result = resolve_layers([{"C": "${A}", "B": "${C}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.values, {})

    def test_multiple_cycles_and_dependents(self) -> None:
        layer = {"A": "${B}", "B": "${A}", "X": "${Y}", "Y": "${X}", "P": "${A}${OK}", "OK": "1"}
        result = resolve_layers([layer])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))
        self.assertEqual(result.unresolved, ("A", "B", "P", "X", "Y"))
        self.assertEqual(result.values, {"OK": "1"})
        self.assertEqual(result.missing, ())

    def test_require_reports_names_only(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}", "C": "hunter2${NOPE}"}])
        with self.assertRaises(EnvResolveError) as ctx:
            result.require()
        message = str(ctx.exception)
        self.assertEqual(message, "unresolved environment: C -> missing NOPE; cycle A -> B -> A")
        self.assertNotIn("hunter2", message)


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_layers(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_not_a_sequence(self) -> None:
        for bad in (None, {"A": "1"}, "A=1", b"A=1", 3):
            with self.subTest(bad=bad):
                self.assert_invalid(bad, "layers must be a sequence of mappings")

    def test_layer_not_a_mapping(self) -> None:
        self.assert_invalid([{}, [("A", "1")]], "layer 1 is not a mapping")

    def test_invalid_keys(self) -> None:
        for key in ("", "1A", "A-B", "A B", 7, None):
            with self.subTest(key=key):
                self.assert_invalid([{key: "v"}], f"layer 0: invalid key {key!r}")

    def test_non_string_value(self) -> None:
        for value in (None, 1, b"x", ["x"]):
            with self.subTest(value=value):
                self.assert_invalid([{"A": value}], "layer 0 key 'A': value must be a string")

    def test_unterminated_reference(self) -> None:
        self.assert_invalid(
            [{"A": "ok"}, {"A": "x${B"}], "layer 1 key 'A': unterminated reference at offset 1"
        )

    def test_invalid_reference_names(self) -> None:
        for template in ("${}", "${1A}", "${A B}", "${A:+x}", "${A-x}", "${:-x}"):
            with self.subTest(template=template):
                self.assert_invalid(
                    [{"A": template}], "layer 0 key 'A': invalid reference at offset 0"
                )

    def test_nested_default_rejected(self) -> None:
        self.assert_invalid(
            [{"A": "ab${B:-${C}}"}], "layer 0 key 'A': nested reference in default at offset 2"
        )

    def test_overridden_values_are_still_validated(self) -> None:
        self.assert_invalid(
            [{"A": "${"}, {"A": "fine"}], "layer 0 key 'A': unterminated reference at offset 0"
        )

    def test_error_message_does_not_leak_value(self) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_layers([{"TOKEN": "hunter2${"}])
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
