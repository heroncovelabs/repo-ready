import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d28f_env_resolve_166 import (
    EnvResolveError,
    MissingReference,
    Resolution,
    resolve_env,
)


class TestHappyPaths(unittest.TestCase):
    def test_plain_values_pass_through(self) -> None:
        result = resolve_env([{"B": "two", "A": "one"}])
        self.assertEqual(result, Resolution({"A": "one", "B": "two"}, (), (), ()))
        self.assertTrue(result.ok)

    def test_later_layers_override_earlier(self) -> None:
        result = resolve_env([{"A": "base", "B": "keep"}, {"A": "override"}])
        self.assertEqual(result.values, {"A": "override", "B": "keep"})

    def test_references_resolve_across_layers(self) -> None:
        result = resolve_env([{"HOST": "db", "PORT": "5432"}, {"URL": "pg://${HOST}:${PORT}/app"}])
        self.assertEqual(result.values["URL"], "pg://db:5432/app")

    def test_reference_uses_overriding_layer(self) -> None:
        result = resolve_env([{"MODE": "dev", "TAG": "app-${MODE}"}, {"MODE": "prod"}])
        self.assertEqual(result.values["TAG"], "app-prod")

    def test_chained_references(self) -> None:
        result = resolve_env([{"A": "${B}!", "B": "${C}${C}", "C": "x"}])
        self.assertEqual(result.values, {"A": "xx!", "B": "xx", "C": "x"})

    def test_default_used_when_undefined(self) -> None:
        result = resolve_env([{"A": "${NOPE:-fallback}"}])
        self.assertEqual(result.values, {"A": "fallback"})
        self.assertTrue(result.ok)

    def test_default_used_when_empty(self) -> None:
        result = resolve_env([{"EMPTY": "", "A": "${EMPTY:-fallback}"}])
        self.assertEqual(result.values["A"], "fallback")

    def test_default_ignored_when_defined(self) -> None:
        result = resolve_env([{"SET": "value", "A": "${SET:-fallback}"}])
        self.assertEqual(result.values["A"], "value")

    def test_nested_default_references(self) -> None:
        result = resolve_env([{"B": "bee", "A": "${X:-${Y:-${B}}-end}"}])
        self.assertEqual(result.values["A"], "bee-end")

    def test_empty_default(self) -> None:
        result = resolve_env([{"A": "<${X:-}>"}])
        self.assertEqual(result.values["A"], "<>")

    def test_dollar_escapes_and_literals(self) -> None:
        result = resolve_env([{"A": "$$HOME costs $5 and $${X}", "B": "${X:-$$}"}])
        self.assertEqual(result.values, {"A": "$HOME costs $5 and ${X}", "B": "$"})

    def test_accepts_any_sequence_and_mapping(self) -> None:
        result = resolve_env(({"A": "1"}, OrderedDict(B="${A}")))
        self.assertEqual(result.values, {"A": "1", "B": "1"})


class TestEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(resolve_env([]), Resolution({}, (), (), ()))

    def test_empty_layers(self) -> None:
        self.assertEqual(resolve_env([{}, {}]), Resolution({}, (), (), ()))

    def test_empty_value(self) -> None:
        self.assertEqual(resolve_env([{"A": ""}]).values, {"A": ""})

    def test_single_character_names(self) -> None:
        result = resolve_env([{"_": "u", "a": "${_}"}])
        self.assertEqual(result.values, {"_": "u", "a": "u"})

    def test_names_are_case_sensitive(self) -> None:
        result = resolve_env([{"path": "lower", "A": "${PATH:-none}"}])
        self.assertEqual(result.values["A"], "none")

    def test_values_sorted_by_key(self) -> None:
        result = resolve_env([{"c": "3", "a": "1"}, {"b": "2"}])
        self.assertEqual(list(result.values), ["a", "b", "c"])

    def test_result_is_frozen(self) -> None:
        result = resolve_env([])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.missing = ()  # type: ignore[misc]

    def test_does_not_mutate_inputs(self) -> None:
        layers = [{"A": "${B}"}, {"B": "x"}]
        resolve_env(layers)
        self.assertEqual(layers, [{"A": "${B}"}, {"B": "x"}])

    def test_deterministic_across_insertion_order(self) -> None:
        forward = {"A": "${Z}", "B": "${C}", "C": "${B}", "D": "${Y}"}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(resolve_env([forward]), resolve_env([backward]))


class TestMissingReferences(unittest.TestCase):
    def test_missing_reference_expands_empty(self) -> None:
        result = resolve_env([{"A": "x${NOPE}y"}])
        self.assertEqual(result.values, {"A": "xy"})
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))
        self.assertFalse(result.ok)

    def test_missing_sorted_and_deduplicated(self) -> None:
        result = resolve_env([{"B": "${Z}${Y}${Z}", "A": "${Z}"}])
        self.assertEqual(
            result.missing,
            (MissingReference("A", "Z"), MissingReference("B", "Y"), MissingReference("B", "Z")),
        )

    def test_missing_inside_used_default(self) -> None:
        result = resolve_env([{"A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, (MissingReference("A", "Y"),))

    def test_unused_default_not_reported(self) -> None:
        result = resolve_env([{"X": "set", "A": "${X:-${Y}}"}])
        self.assertEqual(result.missing, ())

    def test_missing_attributed_to_referencing_key(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${NOPE}"}])
        self.assertEqual(result.missing, (MissingReference("B", "NOPE"),))
        self.assertEqual(result.values, {"A": "", "B": ""})


class TestCycles(unittest.TestCase):
    def test_self_reference(self) -> None:
        result = resolve_env([{"A": "${A}", "B": "ok"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.unresolved, ("A",))
        self.assertEqual(result.values, {"B": "ok"})
        self.assertFalse(result.ok)

    def test_cycle_rotated_to_smallest_name(self) -> None:
        result = resolve_env([{"C": "${A}", "A": "${B}", "B": "${C}"}])
        self.assertEqual(result.cycles, (("A", "B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, {})

    def test_dependents_of_cycle_are_unresolved(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${C}", "C": "${B}", "D": "plain"}])
        self.assertEqual(result.cycles, (("B", "C"),))
        self.assertEqual(result.unresolved, ("A", "B", "C"))
        self.assertEqual(result.values, {"D": "plain"})

    def test_default_does_not_break_cycle(self) -> None:
        result = resolve_env([{"A": "${B:-x}", "B": "${A:-y}"}])
        self.assertEqual(result.cycles, (("A", "B"),))
        self.assertEqual(result.values, {})

    def test_cycle_through_default(self) -> None:
        result = resolve_env([{"A": "${NOPE:-${A}}"}])
        self.assertEqual(result.cycles, (("A",),))

    def test_multiple_cycles_reported(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}${C}", "C": "${B}", "X": "${X}"}])
        self.assertEqual(result.cycles, (("A", "B"), ("B", "C"), ("X",)))

    def test_cycle_and_missing_together(self) -> None:
        result = resolve_env([{"A": "${A}${NOPE}"}])
        self.assertEqual(result.cycles, (("A",),))
        self.assertEqual(result.missing, (MissingReference("A", "NOPE"),))

    def test_overridden_value_breaks_cycle(self) -> None:
        result = resolve_env([{"A": "${B}", "B": "${A}"}, {"B": "fixed"}])
        self.assertEqual(result.values, {"A": "fixed", "B": "fixed"})
        self.assertTrue(result.ok)


class TestInvalidInput(unittest.TestCase):
    def assert_error(self, layers: object, message: str) -> None:
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env(layers)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_not_a_sequence(self) -> None:
        for layers in (None, {"A": "1"}, "A=1", b"A=1", 3):
            with self.subTest(layers=layers):
                self.assert_error(layers, "layers must be a sequence of mappings")

    def test_layer_not_a_mapping(self) -> None:
        self.assert_error([{}, [("A", "1")]], "layer 1 must be a mapping, got list")

    def test_invalid_names(self) -> None:
        for key in ("", "1A", "A-B", "A B", "${A}"):
            with self.subTest(key=key):
                self.assert_error([{key: "v"}], f"layer 0: invalid variable name {key!r}")

    def test_non_string_key(self) -> None:
        self.assert_error([{1: "v"}], "layer 0: invalid variable name 1")

    def test_non_string_value(self) -> None:
        self.assert_error([{"A": 1}], "layer 0 key 'A': value must be a string, got int")
        self.assert_error([{"A": None}], "layer 0 key 'A': value must be a string, got NoneType")

    def test_malformed_references(self) -> None:
        cases = {
            "${": 0,
            "ab${}": 2,
            "${A": 0,
            "x${A:-": 1,
            "${A:-${B}": 0,
            "${1A}": 0,
            "${A-b}": 0,
            "${A:b}": 0,
            "${A B}": 0,
            "${A:-${}}": 5,
        }
        for template, offset in cases.items():
            with self.subTest(template=template):
                self.assert_error(
                    [{"K": template}], f"layer 0 key 'K': malformed reference at offset {offset}"
                )

    def test_overridden_malformed_value_still_rejected(self) -> None:
        self.assert_error([{"A": "${"}, {"A": "fine"}], "layer 0 key 'A': malformed reference at offset 0")

    def test_error_does_not_leak_value(self) -> None:
        secret = "hunter2"
        with self.assertRaises(EnvResolveError) as ctx:
            resolve_env([{"TOKEN": secret + "${"}])
        self.assertNotIn(secret, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
