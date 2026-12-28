import unittest
from collections import OrderedDict

from repo_ready.d28f_env_resolve_216 import (
    EnvResolution,
    EnvResolveError,
    MissingReference,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values_and_references(self) -> None:
        result = resolve_env([{"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/app"}])
        self.assertEqual(result.values, {"HOST": "db", "PORT": "5432", "URL": "pg://db:5432/app"})
        self.assertTrue(result.ok)
        self.assertEqual((result.unresolved, result.missing, result.cycles), ((), (), ()))
        self.assertEqual(result.diagnostics(), ())

    def test_later_layers_override_earlier(self) -> None:
        base = {"ENV": "dev", "NAME": "app-${ENV}"}
        override = {"ENV": "prod"}
        self.assertEqual(resolve_env([base, override]).values, {"ENV": "prod", "NAME": "app-prod"})
        self.assertEqual(resolve_env([override, base]).values, {"ENV": "dev", "NAME": "app-dev"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "SET": "x", "A": "${UNSET:-d1}", "B": "${EMPTY:-d2}", "C": "${SET:-d3}"}])
        self.assertEqual(result.values["A"], "d1")
        self.assertEqual(result.values["B"], "d2")
        self.assertEqual(result.values["C"], "x")
        self.assertTrue(result.ok)

    def test_empty_default_and_empty_value_without_default(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "<${UNSET:-}>", "B": "<${EMPTY}>"}])
        self.assertEqual(result.values["A"], "<>")
        self.assertEqual(result.values["B"], "<>")

    def test_nested_defaults_are_expanded(self) -> None:
        result = resolve_env([{"FALLBACK": "fb", "A": "${X:-${Y:-${FALLBACK}}}", "B": "${X:-pre-${FALLBACK}-post}"}])
        self.assertEqual(result.values["A"], "fb")
        self.assertEqual(result.values["B"], "pre-fb-post")

    def test_default_is_lazy(self) -> None:
        result = resolve_env([{"SET": "v", "A": "${SET:-${NOPE}}"}])
        self.assertEqual(result.values["A"], "v")
        self.assertEqual(result.missing, ())

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve_env([{"A": "$$HOME", "B": "cost $5", "C": "$${A}", "D": "trailing $", "E": "a}b"}])
        self.assertEqual(
            result.values,
            {"A": "$HOME", "B": "cost $5", "C": "${A}", "D": "trailing $", "E": "a}b"},
        )

    def test_transitive_chain(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(200)}
        layer["V200"] = "end"
        result = resolve_env([layer])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["V0"], "end")

    def test_accepts_any_mapping_and_tuple_of_layers(self) -> None:
        result = resolve_env((OrderedDict([("B", "${A}"), ("A", "1")]),))
        self.assertEqual(result.values, {"A": "1", "B": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for layers in ([], (), [{}], [{}, {}]):
            with self.subTest(layers=layers):
                self.assertEqual(resolve_env(layers), EnvResolution({}, (), (), ()))

    def test_values_are_sorted_regardless_of_input_order(self) -> None:
        first = resolve_env([{"Z": "1", "A": "${Z}", "M": "2"}])
        second = resolve_env([{"M": "2", "A": "${Z}", "Z": "1"}])
        self.assertEqual(list(first.values), ["A", "M", "Z"])
        self.assertEqual(first, second)

    def test_boundary_names(self) -> None:
        result = resolve_env([{"_": "u", "a1": "${_}", "A_B_9": "${a1}"}])
        self.assertEqual(result.values, {"A_B_9": "u", "_": "u", "a1": "u"})


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference_is_reported(self) -> None:
        result = resolve_env([{"URL": "${HOST}:${PORT}", "PORT": "80", "OTHER": "${HOST}"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, {"PORT": "80"})
        self.assertEqual(result.unresolved, ("OTHER", "URL"))
        self.assertEqual(
            result.missing,
            (MissingReference("HOST", "OTHER"), MissingReference("HOST", "URL")),
        )
        self.assertEqual(
            result.diagnostics(),
            (
                "missing variable 'HOST' referenced by 'OTHER'",
                "missing variable 'HOST' referenced by 'URL'",
            ),
        )

    def test_missing_inside_used_default(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("Y", "A"),))
        self.assertEqual(result.unresolved, ("A",))

    def test_dependents_of_failures_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${MISSING}", "B": "${A}", "C": "${B:-fallback}", "D": "ok"}])
        self.assertEqual(result.values, {"D": "ok"})
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.missing, (MissingReference("MISSING", "A"),))

    def test_self_reference_cycle(self) -> None:
        result = resolve_env([{"A": "x${A}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))
        self.assertEqual(result.diagnostics(), ("reference cycle: A -> A",))

    def test_cycle_is_reported_once_and_normalised(self) -> None:
        expected = (("A", "B", "C"),)
        for layer in (
            {"A": "${B}", "B": "${C}", "C": "${A}"},
            {"C": "${A}", "B": "${C}", "A": "${B}"},
        ):
            with self.subTest(layer=layer):
                result = resolve_env([layer, {"D": "${B}", "E": "fine"}])
                self.assertEqual(result.cycles, expected)
                self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
                self.assertEqual(result.values, {"E": "fine"})
                self.assertEqual(result.diagnostics(), ("reference cycle: A -> B -> C -> A",))

    def test_cycle_through_default(self) -> None:
        result = resolve_env([{"A": "${X:-${B}}", "B": "${A}"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.unresolved, ("A", "B"))

    def test_multiple_cycles_are_sorted(self) -> None:
        result = resolve_env([{"Y": "${Z}", "Z": "${Y}", "B": "${A}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("Y", "Z")))

    def test_override_can_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})


class TestInvalidInput(unittest.TestCase):
    def test_rejects_non_sequence_layers(self) -> None:
        for layers in (None, {"A": "1"}, "A=1", 3):
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                resolve_env(layers)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [None],
            ["A=1"],
            [[("A", "1")]],
            [{1: "x"}],
            [{"A": 1}],
            [{"A": None}],
            [{"A": b"x"}],
        ]
        for layers in cases:
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                resolve_env(layers)

    def test_rejects_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", " A", "Ä"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                resolve_env([{name: "x"}])

    def test_rejects_malformed_templates(self) -> None:
        for template in ("${", "${}", "${1A}", "${A", "${A:-x", "${A-x}", "${A:x}", "${A:-${B}", "${ A}"):
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                resolve_env([{"T": template}])

    def test_error_is_value_error_and_names_owner(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            resolve_env([{"OK": "1"}, {"BROKEN": "${A"}])
        self.assertIn("BROKEN", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
