import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_186 import (
    EnvResolution,
    EnvResolveError,
    MissingReference,
    merge_layers,
    resolve_env,
)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_output_is_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "base"}, {"A": "override"}, {}])
        self.assertEqual(merged, {"A": "override", "B": "1"})
        self.assertEqual(list(merged), ["A", "B"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(({},)), {})

    def test_accepts_any_mapping(self) -> None:
        self.assertEqual(merge_layers([MappingProxyType({"X": "1"})]), {"X": "1"})


class TestResolveHappyPaths(unittest.TestCase):
    def test_plain_values_and_references(self) -> None:
        result = resolve_env([{"HOST": "localhost", "URL": "http://${HOST}:${PORT}/"}, {"PORT": "80"}])
        self.assertEqual(
            result.values,
            {"HOST": "localhost", "PORT": "80", "URL": "http://localhost:80/"},
        )
        self.assertTrue(result.ok)
        self.assertEqual((result.missing, result.cycles, result.unresolved), ((), (), ()))

    def test_chained_references_across_layers(self) -> None:
        result = resolve_env([{"A": "${B}-a", "B": "${C}-b"}, {"C": "c"}])
        self.assertEqual(result.values["A"], "c-b-a")

    def test_override_changes_referenced_value(self) -> None:
        result = resolve_env([{"ENV": "dev", "DB": "db-${ENV}"}, {"ENV": "prod"}])
        self.assertEqual(result.values["DB"], "db-prod")

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "${UNSET:-x}", "B": "${EMPTY:-y}"}])
        self.assertEqual(result.values, {"A": "x", "B": "y", "EMPTY": ""})

    def test_default_ignored_when_value_set(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-fallback}"}])
        self.assertEqual(result.values["A"], "v")

    def test_empty_reference_without_default_is_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "<${EMPTY}>"}])
        self.assertEqual(result.values["A"], "<>")

    def test_empty_default(self) -> None:
        self.assertEqual(resolve_env([{"A": "${UNSET:-}"}]).values["A"], "")

    def test_nested_default_references(self) -> None:
        result = resolve_env([{"B": "bee", "A": "${X:-${Y:-${B}}!}"}])
        self.assertEqual(result.values["A"], "bee!")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-${MISSING}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["A"], "v")

    def test_literal_dollars_and_braces(self) -> None:
        result = resolve_env([{"A": "$$HOME cost $5 {x} } $${NOT}"}])
        self.assertEqual(result.values["A"], "$HOME cost $5 {x} } ${NOT}")

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([]), EnvResolution({}, (), (), ()))
        self.assertTrue(resolve_env([{}, {}]).ok)

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        layer = {"Z": "${A}", "A": "${M}", "M": "${A}", "Q": "${NOPE}${GONE}", "B": "ok"}
        first = resolve_env([layer])
        second = resolve_env([dict(reversed(list(layer.items())))])
        self.assertEqual(first, second)
        self.assertEqual(list(first.values), ["B"])

    def test_long_chain(self) -> None:
        layer = {f"V{i:03d}": f"${{V{i + 1:03d}}}" for i in range(150)}
        layer["V150"] = "end"
        self.assertEqual(resolve_env([layer]).values["V000"], "end")


class TestResolveDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"A": "${NOPE}", "B": "${A}", "C": "fine"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"C": "fine"})
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))
        self.assertEqual(result.unresolved, ("A", "B"))
        self.assertEqual(result.cycles, ())

    def test_all_missing_references_reported_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"B": "${Z}${Y}${Z}", "A": "${X:-${W}}"}])
        self.assertEqual(
            result.missing,
            (
                MissingReference("A", "W"),
                MissingReference("B", "Y"),
                MissingReference("B", "Z"),
            ),
        )

    def test_self_reference_cycle(self) -> None:
        result = resolve_env([{"A": "x${A}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_cycle_is_rotated_to_smallest_name(self) -> None:
        result = resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}", "D": "${B}", "E": "e"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(result.values, {"E": "e"})

    def test_cycle_through_default(self) -> None:
        result = resolve_env([{"A": "${UNSET:-${B}}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))

    def test_cycle_via_empty_value_with_default(self) -> None:
        result = resolve_env([{"A": "${B:-1}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.values, {})

    def test_multiple_cycles_sorted(self) -> None:
        result = resolve_env([{"Y": "${X}", "X": "${Y}", "B": "${A}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))

    def test_missing_and_cycle_together(self) -> None:
        result = resolve_env([{"A": "${A}${NOPE}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_must_be_sequence(self) -> None:
        for bad in ({"A": "1"}, "A=1", b"A=1", None, 3, {"A", "B"}):
            with self.subTest(bad=bad):
                self.assert_error(bad, "layers must be a sequence of mappings")

    def test_layer_must_be_mapping(self) -> None:
        self.assert_error([{}, [("A", "1")]], "layer 1 is not a mapping")
        self.assert_error([None], "layer 0 is not a mapping")

    def test_invalid_names(self) -> None:
        for bad in ("", "1A", "A-B", "A B", "Ä", 5, None):
            with self.subTest(bad=bad):
                self.assert_error([{bad: "x"}], f"layer 0 has invalid variable name {bad!r}")

    def test_values_must_be_strings(self) -> None:
        for bad in (None, 1, b"x", ["x"]):
            with self.subTest(bad=bad):
                self.assert_error([{"OK": "1"}, {"A": bad}], "layer 1 value for A is not a string")

    def test_malformed_templates(self) -> None:
        cases = {
            "${": (2, "expected variable name"),
            "${A": (3, "unterminated '${'"),
            "x${}": (3, "expected variable name"),
            "${1A}": (2, "expected variable name"),
            "${A B}": (3, "unexpected ' '"),
            "${A:x}": (3, "unexpected ':'"),
            "${A-x}": (3, "unexpected '-'"),
            "${A:-x": (6, "unterminated '${'"),
            "${A:-${B}": (9, "unterminated '${'"),
        }
        for template, (offset, reason) in cases.items():
            with self.subTest(template=template):
                self.assert_error(
                    [{"V": template}], f"malformed template in V at offset {offset}: {reason}"
                )

    def test_malformed_template_raises_even_if_unreferenced(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_env([{"A": "ok"}, {"B": "${"}])


if __name__ == "__main__":
    unittest.main()
