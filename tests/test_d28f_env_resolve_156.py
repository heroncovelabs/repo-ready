import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_156 import (
    EnvCycleError,
    EnvMissingError,
    EnvResolveError,
    MissingReference,
    Resolution,
    merge_layers,
    resolve,
)


class TestMergeLayers(unittest.TestCase):
    def test_later_layers_override(self) -> None:
        merged = merge_layers([{"A": "1", "B": "2"}, {"B": "3"}, MappingProxyType({"C": ""})])
        self.assertEqual(merged, {"A": "1", "B": "3", "C": ""})

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_layers([]), {})
        self.assertEqual(merge_layers(({}, {})), {})

    def test_rejects_malformed_records(self) -> None:
        type_cases = ["A=1", b"A", {"A": "1"}, None, [["A", "1"]], [{1: "x"}], [{"A": 1}], [{"A": None}]]
        for layers in type_cases:
            with self.subTest(layers=layers), self.assertRaises(TypeError):
                merge_layers(layers)
        for name in ("", "1A", "A-B", "A B", "É"):
            with self.subTest(name=name), self.assertRaises(EnvResolveError):
                merge_layers([{name: "x"}])

    def test_error_names_the_layer(self) -> None:
        with self.assertRaisesRegex(TypeError, "layer 1"):
            merge_layers([{}, "oops"])


class TestResolve(unittest.TestCase):
    def test_plain_and_nested_references(self) -> None:
        result = resolve([{"HOST": "db", "PORT": "5432", "URL": "pg://${HOST}:${PORT}/${NAME}"}, {"NAME": "app"}])
        self.assertEqual(result, Resolution(values={"HOST": "db", "NAME": "app", "PORT": "5432", "URL": "pg://db:5432/app"}))

    def test_layer_override_applies_before_resolution(self) -> None:
        result = resolve([{"ENV": "dev", "TAG": "${ENV}-1"}, {"ENV": "prod"}])
        self.assertEqual(result.values["TAG"], "prod-1")

    def test_defaults(self) -> None:
        result = resolve([{"EMPTY": "", "SET": "x", "A": "${UNSET:-d}", "B": "${EMPTY:-e}", "C": "${SET:-no}", "D": "${UNSET:-}"}])
        self.assertEqual(result.values, {"A": "d", "B": "e", "C": "x", "D": "", "EMPTY": "", "SET": "x"})
        self.assertEqual(result.missing, ())

    def test_nested_default_templates(self) -> None:
        result = resolve([{"FALLBACK": "fb", "V": "${A:-${B:-${FALLBACK}}}", "W": "${A:-{x}}"}])
        self.assertEqual(result.values["V"], "fb")
        # A bare "{" does not nest: the default is "{x" and the last "}" is literal.
        self.assertEqual(result.values["W"], "{x}")
        self.assertEqual(resolve([{"W": "${A:-${B}}}"}]).values["W"], "}")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve([{"SET": "x", "V": "${SET:-${MISSING}}"}])
        self.assertEqual(result.values["V"], "x")
        self.assertEqual(result.missing, ())

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve([{"A": "$$HOME", "B": "cost $5", "C": "end$", "D": "$${A}", "E": "${X:-$$}"}])
        self.assertEqual(result.values, {"A": "$HOME", "B": "cost $5", "C": "end$", "D": "${A}", "E": "$"})

    def test_empty_inputs(self) -> None:
        self.assertEqual(resolve([]), Resolution(values={}))
        self.assertEqual(resolve([{"A": ""}]).values, {"A": ""})

    def test_deterministic_sorted_output(self) -> None:
        layers = [{"Z": "${Y}", "Y": "${M}", "A": "${M}", "M": "${GONE}${ALSO}"}]
        first = resolve(layers)
        self.assertEqual(list(first.values), ["A", "M", "Y", "Z"])
        self.assertEqual(first.missing, (MissingReference("ALSO", "M"), MissingReference("GONE", "M")))
        self.assertEqual(first, resolve([dict(reversed(list(layers[0].items())))]))

    def test_missing_references_are_reported(self) -> None:
        result = resolve([{"A": "<${X}>", "B": "${X}${Y}"}])
        self.assertEqual(result.values, {"A": "<>", "B": ""})
        self.assertEqual(
            result.missing,
            (MissingReference("X", "A"), MissingReference("X", "B"), MissingReference("Y", "B")),
        )

    def test_strict_mode_raises_with_all_missing(self) -> None:
        with self.assertRaises(EnvMissingError) as caught:
            resolve([{"A": "${X}", "B": "${Y}"}], strict=True)
        self.assertEqual(caught.exception.missing, (MissingReference("X", "A"), MissingReference("Y", "B")))
        self.assertIn("X (referenced by A)", str(caught.exception))
        self.assertEqual(resolve([{"A": "${X:-1}"}], strict=True).values, {"A": "1"})

    def test_cycles(self) -> None:
        cases = [
            (("A", "A"), [{"A": "${A}"}]),
            (("A", "A"), [{"A": "${A:-fallback}"}]),
            (("A", "B", "A"), [{"A": "${B}", "B": "${A}"}]),
            (("A", "B", "C", "A"), [{"A": "x${B}", "B": "${C:-1}", "C": "${A}"}]),
        ]
        for cycle, layers in cases:
            with self.subTest(cycle=cycle), self.assertRaises(EnvCycleError) as caught:
                resolve(layers)
            self.assertEqual(caught.exception.cycle, cycle)
            self.assertIn(" -> ".join(cycle), str(caught.exception))

    def test_cycle_reported_from_entry_point(self) -> None:
        with self.assertRaises(EnvCycleError) as caught:
            resolve([{"A": "${B}", "B": "${C}", "C": "${B}"}])
        self.assertEqual(caught.exception.cycle, ("B", "C", "B"))

    def test_diamond_is_not_a_cycle(self) -> None:
        result = resolve([{"A": "${B}${C}", "B": "${D}", "C": "${D}", "D": "d"}])
        self.assertEqual(result.values["A"], "dd")

    def test_rejects_malformed_templates(self) -> None:
        for template in ("${", "${A", "${}", "${1A}", "${A-b}", "${A:b}", "${A:-x", "${A:-${B}", "${ A}"):
            with self.subTest(template=template), self.assertRaises(EnvResolveError):
                resolve([{"V": template}])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            resolve([{}], strict="yes")
        with self.assertRaises(TypeError):
            resolve("A=1")

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(EnvCycleError, EnvResolveError))
        self.assertTrue(issubclass(EnvMissingError, EnvResolveError))
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
