import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d30a_env_resolve_206 import (
    EnvResolution,
    EnvResolveError,
    MissingReference,
    Reference,
    parse_template,
    resolve_env,
)


class TestParseTemplate(unittest.TestCase):
    def test_plain_text(self) -> None:
        self.assertEqual(parse_template("hello"), ("hello",))

    def test_empty_template(self) -> None:
        self.assertEqual(parse_template(""), ())

    def test_references_and_escape(self) -> None:
        self.assertEqual(
            parse_template("a${X}$$b${Y:-d${Z}}}"),
            ("a", Reference("X"), "$b", Reference("Y", ("d", Reference("Z"))), "}"),
        )

    def test_empty_default(self) -> None:
        self.assertEqual(parse_template("${X:-}"), (Reference("X", ()),))

    def test_malformed_templates(self) -> None:
        for template in (
            "$",
            "a$",
            "$X",
            "${",
            "${X",
            "${X:-d",
            "${X:-${Y}",
            "${}",
            "${1X}",
            "${X-d}",
            "${X:d}",
            "${X Y}",
            "${X\n}",
            "${X:-$Y}",
        ):
            with self.subTest(template=template):
                with self.assertRaises(EnvResolveError):
                    parse_template(template)

    def test_rejects_non_str_and_nul(self) -> None:
        for template in (None, 1, b"x", "a\x00b"):
            with self.subTest(template=template):
                with self.assertRaises(EnvResolveError):
                    parse_template(template)  # type: ignore[arg-type]

    def test_deeply_nested_defaults_raise_cleanly(self) -> None:
        template = "${X:-" * 5000 + "}" * 5000
        with self.assertRaises(EnvResolveError):
            parse_template(template)


class TestResolveHappyPath(unittest.TestCase):
    def test_empty_layers(self) -> None:
        result = resolve_env([])
        self.assertEqual(result, EnvResolution((), (), (), ()))
        self.assertTrue(result.ok)
        self.assertEqual(resolve_env([{}, {}]), result)

    def test_literals_and_references(self) -> None:
        result = resolve_env([{"HOST": "localhost", "URL": "http://${HOST}:${PORT}/", "PORT": "80"}])
        self.assertEqual(
            result.values,
            (("HOST", "localhost"), ("PORT", "80"), ("URL", "http://localhost:80/")),
        )
        self.assertTrue(result.ok)

    def test_later_layer_wins(self) -> None:
        result = resolve_env(
            [
                {"HOST": "prod.example", "URL": "https://${HOST}"},
                {"HOST": "dev.local"},
            ]
        )
        self.assertEqual(result.as_dict(), {"HOST": "dev.local", "URL": "https://dev.local"})

    def test_default_used_when_undefined_or_empty(self) -> None:
        result = resolve_env(
            [{"EMPTY": "", "A": "${UNSET:-one}", "B": "${EMPTY:-two}", "C": "${EMPTY}"}]
        )
        self.assertEqual(result.as_dict(), {"A": "one", "B": "two", "C": "", "EMPTY": ""})
        self.assertEqual(result.missing, ())

    def test_default_ignored_when_value_set(self) -> None:
        result = resolve_env([{"A": "set", "B": "${A:-unused}"}])
        self.assertEqual(result.as_dict()["B"], "set")

    def test_nested_default_references(self) -> None:
        result = resolve_env([{"FALLBACK": "fb", "A": "${UNSET:-<${FALLBACK}>}"}])
        self.assertEqual(result.as_dict()["A"], "<fb>")

    def test_unused_default_is_not_expanded(self) -> None:
        result = resolve_env([{"A": "x", "B": "${A:-${MISSING}}"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.missing, ())

    def test_dollar_escape_and_stray_brace(self) -> None:
        result = resolve_env([{"A": "cost $$5 }"}])
        self.assertEqual(result.as_dict(), {"A": "cost $5 }"})

    def test_resolved_values_are_not_rescanned(self) -> None:
        result = resolve_env([{"A": "$${B}", "C": "${A}"}])
        self.assertEqual(result.as_dict(), {"A": "${B}", "C": "${B}"})

    def test_accepts_tuple_and_read_only_mappings(self) -> None:
        result = resolve_env((MappingProxyType({"A": "1"}),))
        self.assertEqual(result.as_dict(), {"A": "1"})

    def test_long_chain(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(100)}
        layer["V100"] = "end"
        self.assertEqual(resolve_env([layer]).as_dict()["V0"], "end")


class TestDiagnostics(unittest.TestCase):
    def test_missing_reference(self) -> None:
        result = resolve_env([{"A": "${X}-${Y}", "B": "ok"}])
        self.assertFalse(result.ok)
        self.assertEqual(result.values, (("B", "ok"),))
        self.assertEqual(result.missing, (MissingReference("A", "X"), MissingReference("A", "Y")))
        self.assertEqual(result.unresolved, ("A",))
        self.assertEqual(result.cycles, ())

    def test_missing_in_used_default(self) -> None:
        result = resolve_env([{"A": "${UNSET:-${GONE}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "GONE"),))

    def test_dependents_of_missing_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${X}", "B": "${A}", "C": "${A:-fallback}"}])
        self.assertEqual(result.missing, (MissingReference("A", "X"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, ())

    def test_self_reference_cycle(self) -> None:
        result = resolve_env([{"A": "${A:-x}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))

    def test_cycle_is_canonical_and_reported_once(self) -> None:
        result = resolve_env([{"C": "${A}", "B": "${C}", "A": "${B}", "D": "${B}", "E": "fine"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C", "D"))
        self.assertEqual(result.values, (("E", "fine"),))

    def test_multiple_cycles_sorted(self) -> None:
        result = resolve_env([{"Y": "${X}", "X": "${Y}", "B": "${A}", "A": "${B}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("X", "Y")))

    def test_override_breaks_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "base"}])
        self.assertTrue(result.ok)
        self.assertEqual(result.as_dict(), {"A": "base", "B": "base"})

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        items = [("A", "${B}"), ("B", "${C}"), ("C", "${A}"), ("D", "${M}"), ("E", "e")]
        forward = resolve_env([dict(items)])
        backward = resolve_env([dict(reversed(items))])
        self.assertEqual(forward, backward)
        self.assertEqual(forward, resolve_env([dict(items)]))

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.values = ()  # type: ignore[misc]

    def test_deep_chain_raises_cleanly(self) -> None:
        layer = {f"V{i}": f"${{V{i + 1}}}" for i in range(5000)}
        with self.assertRaises(EnvResolveError):
            resolve_env([layer])


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for layers in (None, "A=1", b"A=1", {"A": "1"}, {"A", "B"}, 3):
            with self.subTest(layers=layers):
                with self.assertRaises(EnvResolveError):
                    resolve_env(layers)  # type: ignore[arg-type]

    def test_layer_must_be_mapping(self) -> None:
        for layer in (None, [("A", "1")], "A=1", 1):
            with self.subTest(layer=layer):
                with self.assertRaisesRegex(EnvResolveError, "layer 1 must be a mapping"):
                    resolve_env([{}, layer])  # type: ignore[list-item]

    def test_invalid_names(self) -> None:
        for name in ("", "1A", "A-B", "A B", "A\n", " A", "Ä", 1, None):
            with self.subTest(name=name):
                with self.assertRaisesRegex(EnvResolveError, "invalid variable name"):
                    resolve_env([{name: "x"}])  # type: ignore[dict-item]

    def test_invalid_values(self) -> None:
        for value in (None, 1, True, b"x", "a\x00b"):
            with self.subTest(value=value):
                with self.assertRaises(EnvResolveError):
                    resolve_env([{"A": value}])  # type: ignore[dict-item]

    def test_malformed_template_in_shadowed_layer(self) -> None:
        with self.assertRaisesRegex(EnvResolveError, "layer 0 variable A"):
            resolve_env([{"A": "${broken"}, {"A": "fine"}])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvResolveError, ValueError))


if __name__ == "__main__":
    unittest.main()
