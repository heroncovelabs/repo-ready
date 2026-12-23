from __future__ import annotations

import configparser
import copy
import unittest

from repo_ready.ini_section_merger_a23p1_d23m2_058 import (
    IniLayer,
    MergedEntry,
    MergedSection,
    MergeResult,
    OverrideViolation,
    merge_ini_layers,
)


class MergeTests(unittest.TestCase):
    def test_later_layer_wins_and_records_provenance(self) -> None:
        result = merge_ini_layers(
            [
                IniLayer("defaults", {"server": {"host": "a", "port": "1"}}),
                IniLayer("site", {"server": {"host": "b"}}),
                IniLayer("local", {"server": {"host": "c"}, "log": {"level": "info"}}),
            ]
        )
        self.assertEqual(
            result.sections,
            (
                MergedSection(
                    "log", ("local",), (MergedEntry("level", "info", "local"),)
                ),
                MergedSection(
                    "server",
                    ("defaults", "site", "local"),
                    (
                        MergedEntry("host", "c", "local", ("defaults", "site")),
                        MergedEntry("port", "1", "defaults"),
                    ),
                ),
            ),
        )
        self.assertTrue(result.ok)

    def test_repeated_value_keeps_original_source(self) -> None:
        result = merge_ini_layers(
            [IniLayer("a", {"s": {"k": "v"}}), IniLayer("b", {"s": {"k": "v"}})],
            locked_keys=[("s", "k")],
        )
        self.assertEqual(result.sections[0].entries, (MergedEntry("k", "v", "a"),))
        self.assertEqual(result.sections[0].layers, ("a", "b"))
        self.assertTrue(result.ok)

    def test_locked_override_is_rejected_and_flagged(self) -> None:
        result = merge_ini_layers(
            [
                IniLayer("base", {"auth": {"mode": "strict"}}),
                IniLayer("user", {"auth": {"mode": "off", "name": "n"}}),
            ],
            locked_keys=[("auth", "mode")],
        )
        self.assertFalse(result.ok)
        self.assertEqual(
            result.violations,
            (OverrideViolation("auth", "mode", "base", "user", "strict", "off"),),
        )
        self.assertEqual(result.as_dict(), {"auth": {"mode": "strict", "name": "n"}})
        self.assertEqual(result.sections[0].entries[0].overridden, ())
        self.assertEqual(result.sections[0].layers, ("base", "user"))

    def test_locked_key_is_set_by_first_declaring_layer(self) -> None:
        result = merge_ini_layers(
            [
                IniLayer("a", {"s": {}}),
                IniLayer("b", {"s": {"k": "first"}}),
                IniLayer("c", {"s": {"k": "second"}}),
            ],
            locked_keys=[("s", "k")],
        )
        self.assertEqual(result.as_dict(), {"s": {"k": "first"}})
        self.assertEqual(result.violations[0].source, "b")
        self.assertEqual(result.violations[0].attempted_by, "c")

    def test_lock_applies_only_to_exact_section_and_key(self) -> None:
        result = merge_ini_layers(
            [
                IniLayer("a", {"s": {"k": "1", "K": "1"}, "t": {"k": "1"}}),
                IniLayer("b", {"s": {"K": "2"}, "t": {"k": "2"}}),
            ],
            locked_keys=[("s", "k"), ("missing", "k")],
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.as_dict(), {"s": {"K": "2", "k": "1"}, "t": {"k": "2"}})

    def test_violations_sorted_by_key_then_precedence(self) -> None:
        result = merge_ini_layers(
            [
                IniLayer("base", {"z": {"k": "0"}, "a": {"y": "0", "x": "0"}}),
                IniLayer("two", {"z": {"k": "1"}, "a": {"y": "1", "x": "1"}}),
                IniLayer("one", {"a": {"x": "2"}}),
            ],
            locked_keys=[("z", "k"), ("a", "y"), ("a", "x")],
        )
        self.assertEqual(
            [(v.section, v.key, v.attempted_by) for v in result.violations],
            [("a", "x", "two"), ("a", "x", "one"), ("a", "y", "two"), ("z", "k", "two")],
        )

    def test_mapping_insertion_order_does_not_matter(self) -> None:
        first = merge_ini_layers([IniLayer("a", {"b": {"y": "1", "x": "2"}, "a": {}})])
        second = merge_ini_layers([IniLayer("a", {"a": {}, "b": {"x": "2", "y": "1"}})])
        self.assertEqual(first, second)
        self.assertEqual(list(first.as_dict()), ["a", "b"])
        self.assertEqual(list(first.as_dict()["b"]), ["x", "y"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(merge_ini_layers([]), MergeResult((), ()))
        self.assertEqual(merge_ini_layers([IniLayer("a", {})]), MergeResult((), ()))
        self.assertEqual(
            merge_ini_layers([IniLayer("a", {"s": {}})]).sections,
            (MergedSection("s", ("a",), ()),),
        )

    def test_empty_value_is_a_real_override(self) -> None:
        result = merge_ini_layers(
            [IniLayer("a", {"s": {"k": "v"}}), IniLayer("b", {"s": {"k": ""}})]
        )
        self.assertEqual(result.as_dict(), {"s": {"k": ""}})

    def test_inputs_are_not_modified_and_generators_are_accepted(self) -> None:
        base = {"s": {"k": "1"}}
        top = {"s": {"k": "2"}}
        before = copy.deepcopy((base, top))
        result = merge_ini_layers(
            (IniLayer(name, data) for name, data in (("a", base), ("b", top))),
            locked_keys=(pair for pair in [("s", "k")]),
        )
        result.as_dict()["s"]["k"] = "changed"
        self.assertEqual((base, top), before)
        self.assertEqual(result.as_dict(), {"s": {"k": "1"}})

    def test_accepts_configparser_sections(self) -> None:
        parser = configparser.ConfigParser()
        parser.read_string("[s]\nName = value\n")
        sections = {name: dict(parser[name]) for name in parser.sections()}
        result = merge_ini_layers([IniLayer("file", sections)])
        self.assertEqual(result.as_dict(), {"s": {"name": "value"}})


class InvalidInputTests(unittest.TestCase):
    def test_invalid_layers_container(self) -> None:
        layer = IniLayer("a", {})
        for value in (None, 1, "ab", b"ab", {"a": layer}, {1}, frozenset(), layer):
            with self.subTest(value=value), self.assertRaises(TypeError):
                merge_ini_layers(value)
        with self.assertRaises(TypeError):
            merge_ini_layers([("a", {})])

    def test_wrong_types_inside_layers(self) -> None:
        layers = (
            IniLayer(1, {}),
            IniLayer("a", []),
            IniLayer("a", {1: {}}),
            IniLayer("a", {"s": "text"}),
            IniLayer("a", {"s": {1: "v"}}),
            IniLayer("a", {"s": {"k": 1}}),
            IniLayer("a", {"s": {"k": None}}),
        )
        for layer in layers:
            with self.subTest(layer=layer), self.assertRaises(TypeError):
                merge_ini_layers([layer])

    def test_empty_names(self) -> None:
        for layer in (
            IniLayer("", {}),
            IniLayer("a", {"": {}}),
            IniLayer("a", {"s": {"": "v"}}),
        ):
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                merge_ini_layers([layer])

    def test_duplicate_layer_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate layer name"):
            merge_ini_layers([IniLayer("a", {}), IniLayer("a", {})])

    def test_invalid_locked_keys(self) -> None:
        type_errors = (None, "s.k", {("s", "k"): 1}, ["sk"], [["s", "k"]], [("s", 1)])
        for value in type_errors:
            with self.subTest(value=value), self.assertRaises(TypeError):
                merge_ini_layers([], locked_keys=value)
        for value in ([("s",)], [("s", "k", "x")], [("", "k")], [("s", "")]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                merge_ini_layers([], locked_keys=value)


if __name__ == "__main__":
    unittest.main()
