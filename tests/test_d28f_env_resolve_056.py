import unittest

from repo_ready.d28f_env_resolve_056 import (
    EnvCycleError,
    EnvMissingKeyError,
    EnvResolution,
    EnvResolveError,
    MissingKey,
    merge_layers,
    resolve_layers,
)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override_and_keys_are_sorted(self) -> None:
        merged = merge_layers([{"B": "1", "A": "base"}, {"A": "override"}, {}])
        self.assertEqual(merged, {"A": "override", "B": "1"})
        self.assertEqual(list(merged), ["A", "B"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(({},)), {})

    def test_rejects_bad_types(self) -> None:
        for layers in ("A=1", {"A": "1"}, None, 3, [["A", "1"]], [{1: "x"}], [{"A": 1}], [{"A": None}]):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                merge_layers(layers)

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "Ä"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                merge_layers([{name: "x"}])


class TestResolveLayers(unittest.TestCase):
    def test_happy_path_with_layering(self) -> None:
        result = resolve_layers(
            [
                {"HOST": "localhost", "PORT": "5432", "URL": "db://${HOST}:${PORT}/app"},
                {"HOST": "db.internal"},
            ]
        )
        self.assertEqual(
            result,
            EnvResolution(
                values={"HOST": "db.internal", "PORT": "5432", "URL": "db://db.internal:5432/app"},
                missing=(),
            ),
        )
        self.assertTrue(result.ok)

    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve_layers([]), EnvResolution(values={}, missing=()))
        self.assertEqual(resolve_layers([{"A": ""}]).values, {"A": ""})

    def test_chained_references(self) -> None:
        result = resolve_layers([{"C": "${B}!", "B": "${A}${A}", "A": "x"}])
        self.assertEqual(result.values, {"A": "x", "B": "xx", "C": "xx!"})

    def test_default_used_when_unset_or_empty(self) -> None:
        result = resolve_layers([{"EMPTY": "", "SET": "v", "X": "${UNSET:-d1}|${EMPTY:-d2}|${SET:-d3}"}])
        self.assertEqual(result.values["X"], "d1|d2|v")
        self.assertTrue(result.ok)

    def test_empty_default_and_empty_value_without_default(self) -> None:
        result = resolve_layers([{"EMPTY": "", "X": "[${UNSET:-}][${EMPTY}]"}])
        self.assertEqual(result.values["X"], "[][]")
        self.assertTrue(result.ok)

    def test_nested_defaults_are_expanded(self) -> None:
        result = resolve_layers([{"FALLBACK": "fb", "X": "${A:-${B:-${FALLBACK}}}"}])
        self.assertEqual(result.values["X"], "fb")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve_layers([{"A": "set", "X": "${A:-${NOPE}}"}])
        self.assertEqual(result.values["X"], "set")
        self.assertEqual(result.missing, ())

    def test_literal_dollars(self) -> None:
        result = resolve_layers([{"A": "v", "X": "$$A $${A} $A $ cost$ {A} ${A}$"}])
        self.assertEqual(result.values["X"], "$A ${A} $A $ cost$ {A} v$")

    def test_default_may_contain_special_characters(self) -> None:
        result = resolve_layers([{"X": "${U:-a:b-c $$ $x {y}"}])
        self.assertEqual(result.values["X"], "a:b-c $ $x {y")

    def test_missing_keys_are_reported_sorted(self) -> None:
        result = resolve_layers([{"Z": "${NOPE}", "A": "${NOPE}-${ALSO:-${GONE}}", "B": "${A}"}])
        self.assertEqual(result.values, {"A": "-", "B": "-", "Z": ""})
        self.assertEqual(
            result.missing,
            (MissingKey("GONE", ("A",)), MissingKey("NOPE", ("A", "Z"))),
        )
        self.assertFalse(result.ok)

    def test_strict_mode_raises_on_missing(self) -> None:
        with self.assertRaises(EnvMissingKeyError) as ctx:
            resolve_layers([{"B": "${X}", "A": "${X}"}], strict=True)
        self.assertEqual(ctx.exception.missing, (MissingKey("X", ("A", "B")),))
        self.assertIn("X (referenced by A, B)", str(ctx.exception))

    def test_strict_mode_passes_when_complete(self) -> None:
        self.assertEqual(resolve_layers([{"A": "${B:-x}"}], strict=True).values, {"A": "x"})

    def test_cycle_detection(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_layers([{"A": "${B}", "B": "${C}", "C": "${A}", "D": "ok"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "C", "A"))
        self.assertIn("A -> B -> C -> A", str(ctx.exception))

    def test_self_reference_is_a_cycle(self) -> None:
        for template in ("${A}", "x${A:-d}"):
            with self.subTest(template=template), self.assertRaises(EnvCycleError) as ctx:
                resolve_layers([{"A": template}])
            self.assertEqual(ctx.exception.cycle, ("A", "A"))

    def test_cycle_through_default(self) -> None:
        with self.assertRaises(EnvCycleError) as ctx:
            resolve_layers([{"A": "${U:-${B}}", "B": "${A}"}])
        self.assertEqual(ctx.exception.cycle, ("A", "B", "A"))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})

    def test_malformed_templates(self) -> None:
        for template in ("${", "${A", "${}", "${1A}", "${A-b}", "${A:-x", "${A:-${B}", "${ A}", "${A:b}"):
            with self.subTest(template=template), self.assertRaises(EnvResolveError) as ctx:
                resolve_layers([{"BAD": template}])
            self.assertNotIsInstance(ctx.exception, (EnvCycleError, EnvMissingKeyError))
            self.assertIn("BAD", str(ctx.exception))

    def test_malformed_unreferenced_template_still_fails(self) -> None:
        with self.assertRaises(EnvResolveError):
            resolve_layers([{"OK": "fine", "Z": "${"}])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            resolve_layers({"A": "1"})
        with self.assertRaises(TypeError):
            resolve_layers([], strict="yes")

    def test_is_deterministic(self) -> None:
        forward = {"C": "${A}${MISS}", "A": "${B:-b}", "B": ""}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(resolve_layers([forward]), resolve_layers([backward]))
        self.assertEqual(list(resolve_layers([backward]).values), ["A", "B", "C"])

    def test_inputs_are_not_mutated(self) -> None:
        layer = {"A": "${B}", "B": "x"}
        resolve_layers([layer])
        self.assertEqual(layer, {"A": "${B}", "B": "x"})


if __name__ == "__main__":
    unittest.main()
