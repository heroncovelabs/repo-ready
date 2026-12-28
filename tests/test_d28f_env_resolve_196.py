import unittest
from types import MappingProxyType

from repo_ready.d28f_env_resolve_196 import (
    EnvResolveError,
    MissingKey,
    Reference,
    Resolution,
    parse_template,
    resolve_layers,
)


class ParseTemplateTests(unittest.TestCase):
    def test_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_literal_only(self) -> None:
        self.assertEqual(parse_template("plain text }"), ("plain text }",))

    def test_reference_and_default(self) -> None:
        self.assertEqual(
            parse_template("a${X}b${Y:-d}"),
            ("a", Reference("X"), "b", Reference("Y", ("d",))),
        )

    def test_empty_default(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ()),))

    def test_nested_default(self) -> None:
        self.assertEqual(
            parse_template("${A:-x${B:-y}z}"),
            (Reference("A", ("x", Reference("B", ("y",)), "z")),),
        )

    def test_escapes_and_bare_dollar(self) -> None:
        self.assertEqual(parse_template("$$5 $HOME $"), ("$5 $HOME $",))
        self.assertEqual(parse_template("$${X}"), ("${X}",))

    def test_malformed_templates(self) -> None:
        for text in ("${", "${}", "${1A}", "${A", "${A:-x", "${A:x}", "${A-x}", "${A B}"):
            with self.subTest(text=text), self.assertRaises(EnvResolveError):
                parse_template(text)

    def test_non_string_template(self) -> None:
        with self.assertRaises(EnvResolveError):
            parse_template(None)  # type: ignore[arg-type]


class ResolveLayersTests(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for layers in ([], (), [{}], [{}, {}]):
            with self.subTest(layers=layers):
                self.assertEqual(resolve_layers(layers), Resolution({}, (), (), ()))
                self.assertTrue(resolve_layers(layers).ok)

    def test_simple_references(self) -> None:
        result = resolve_layers([{"HOST": "localhost", "PORT": "8080", "URL": "http://${HOST}:${PORT}/"}])
        self.assertTrue(result.ok)
        self.assertEqual(
            result.values,
            {"HOST": "localhost", "PORT": "8080", "URL": "http://localhost:8080/"},
        )

    def test_later_layers_override_earlier(self) -> None:
        base = {"ENV": "dev", "NAME": "app-${ENV}"}
        override = {"ENV": "prod"}
        self.assertEqual(resolve_layers([base, override]).values, {"ENV": "prod", "NAME": "app-prod"})
        self.assertEqual(resolve_layers([override, base]).values, {"ENV": "dev", "NAME": "app-dev"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_layers(
            [{"EMPTY": "", "SET": "v", "A": "${UNSET:-a}", "B": "${EMPTY:-b}", "C": "${SET:-c}", "D": "${UNSET:-}"}]
        )
        self.assertEqual(
            result.values,
            {"A": "a", "B": "b", "C": "v", "D": "", "EMPTY": "", "SET": "v"},
        )
        self.assertEqual(result.missing, ())

    def test_nested_default_resolution(self) -> None:
        result = resolve_layers([{"FALLBACK": "fb", "X": "${A:-${B:-${FALLBACK}}}"}])
        self.assertEqual(result.values["X"], "fb")

    def test_unused_default_references_are_not_required(self) -> None:
        result = resolve_layers([{"SET": "v", "X": "${SET:-${NOPE}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.values["X"], "v")

    def test_escaped_dollar_is_not_expanded(self) -> None:
        result = resolve_layers([{"PRICE": "$$5", "RAW": "$${PRICE}"}])
        self.assertEqual(result.values, {"PRICE": "$5", "RAW": "${PRICE}"})

    def test_values_are_sorted(self) -> None:
        result = resolve_layers([{"Z": "1", "A": "2", "M": "${Z}"}])
        self.assertEqual(list(result.values), ["A", "M", "Z"])

    def test_missing_key_diagnostics(self) -> None:
        result = resolve_layers([{"B": "${NOPE}", "A": "${NOPE}${ALSO}", "C": "${B}", "OK": "fine"}])
        self.assertFalse(result.ok)
        self.assertEqual(
            result.missing,
            (MissingKey("ALSO", "A"), MissingKey("NOPE", "A"), MissingKey("NOPE", "B")),
        )
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, {"OK": "fine"})
        self.assertEqual(result.cycles, ())

    def test_missing_inside_used_default(self) -> None:
        result = resolve_layers([{"X": "${UNSET:-${NOPE}}"}])
        self.assertEqual(result.missing, (MissingKey("NOPE", "X"),))
        self.assertEqual(result.unresolved, ("X",))

    def test_self_reference_is_a_cycle(self) -> None:
        result = resolve_layers([{"A": "${A:-x}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))
        self.assertEqual(result.values, {})

    def test_cycle_detection_is_normalised(self) -> None:
        # A enters the cycle at C, so the reported cycle is rotated to start at B.
        result = resolve_layers([{"A": "${C}", "C": "${D}", "D": "${B}", "B": "${C}", "E": "ok"}])
        self.assertEqual(result.cycles, (("B", "C", "D"),))
        self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(result.values, {"E": "ok"})
        self.assertEqual(result.missing, ())

    def test_multiple_cycles_reported(self) -> None:
        result = resolve_layers([{"A": "${B}", "B": "${A}${C}", "C": "${B}", "X": "${Y}", "Y": "${X}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("B", "C"), ("X", "Y")))
        self.assertEqual(result.unresolved, ("A", "B", "C", "X", "Y"))

    def test_deterministic_across_insertion_order(self) -> None:
        items = [("A", "${B}"), ("B", "${A}"), ("C", "${MISSING}"), ("D", "${E:-d}"), ("E", "")]
        forward = resolve_layers([dict(items)])
        backward = resolve_layers([dict(reversed(items))])
        self.assertEqual(forward, backward)

    def test_accepts_any_mapping_and_sequence(self) -> None:
        result = resolve_layers((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.values, {"A": "1"})

    def test_does_not_mutate_inputs(self) -> None:
        layer = {"A": "${B:-x}"}
        resolve_layers([layer])
        self.assertEqual(layer, {"A": "${B:-x}"})


class ValidationTests(unittest.TestCase):
    def test_layers_must_be_sequence_of_mappings(self) -> None:
        for layers in (None, "A=1", b"A=1", {"A": "1"}, 42, {"A"}):
            with self.subTest(layers=layers), self.assertRaises(EnvResolveError):
                resolve_layers(layers)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "layer 1 must be a mapping"):
            resolve_layers([{}, [("A", "1")]])  # type: ignore[list-item]

    def test_invalid_names(self) -> None:
        for key in ("", "1A", "A-B", "A B", 3, None):
            with self.subTest(key=key), self.assertRaisesRegex(EnvResolveError, "invalid variable name"):
                resolve_layers([{key: "x"}])  # type: ignore[dict-item]

    def test_non_string_values(self) -> None:
        for value in (None, 1, True, b"x", ["x"]):
            with self.subTest(value=value), self.assertRaisesRegex(EnvResolveError, "must be a string"):
                resolve_layers([{"A": value}])  # type: ignore[dict-item]

    def test_malformed_template_names_layer_and_key(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, r"layer 1 variable 'B': unterminated"):
            resolve_layers([{"A": "ok"}, {"B": "${A"}])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
