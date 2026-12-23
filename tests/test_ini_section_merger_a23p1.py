import configparser
import copy
import dataclasses
import unittest

from repo_ready.ini_section_merger_a23p1 import (
    ANY_KEY,
    MergeResult,
    OverrideViolation,
    merge_ini_layers,
)

BASE = ("base", {"server": {"host": "localhost", "port": "80"}, "log": {"level": "info"}})
SITE = ("site", {"server": {"port": "8080"}, "cache": {"ttl": "60"}})


class TestMerge(unittest.TestCase):
    def test_later_layer_wins_with_provenance(self) -> None:
        result = merge_ini_layers([BASE, SITE])
        self.assertEqual(
            result.config,
            {
                "cache": {"ttl": "60"},
                "log": {"level": "info"},
                "server": {"host": "localhost", "port": "8080"},
            },
        )
        self.assertEqual(
            result.section_provenance,
            {"cache": ("site",), "log": ("base",), "server": ("base", "site")},
        )
        self.assertEqual(result.key_provenance["server"], {"host": "base", "port": "site"})
        self.assertTrue(result.ok)

    def test_no_layers(self) -> None:
        self.assertEqual(merge_ini_layers([]), MergeResult({}, {}, {}, ()))

    def test_empty_section_is_preserved(self) -> None:
        result = merge_ini_layers([("a", {"empty": {}})])
        self.assertEqual(result.config, {"empty": {}})
        self.assertEqual(result.section_provenance, {"empty": ("a",)})
        self.assertEqual(result.key_provenance, {"empty": {}})

    def test_repeated_value_keeps_original_provenance(self) -> None:
        result = merge_ini_layers(
            [("a", {"s": {"k": "v"}}), ("b", {"s": {"k": "v"}})], [("s", "k")]
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.key_provenance, {"s": {"k": "a"}})
        self.assertEqual(result.section_provenance, {"s": ("a", "b")})

    def test_keys_ignore_case_and_sections_do_not(self) -> None:
        result = merge_ini_layers(
            [("a", {"S": {"Key": "1"}}), ("b", {"S": {"KEY": "2"}, "s": {"key": "3"}})]
        )
        self.assertEqual(result.config, {"S": {"key": "2"}, "s": {"key": "3"}})

    def test_none_and_empty_values_are_distinct(self) -> None:
        result = merge_ini_layers([("a", {"s": {"k": None}}), ("b", {"s": {"k": ""}})])
        self.assertEqual(result.config, {"s": {"k": ""}})
        self.assertEqual(result.key_provenance, {"s": {"k": "b"}})

    def test_default_section_is_not_inherited(self) -> None:
        result = merge_ini_layers([("a", {"DEFAULT": {"k": "v"}, "s": {}})])
        self.assertEqual(result.config, {"DEFAULT": {"k": "v"}, "s": {}})

    def test_accepts_config_parser(self) -> None:
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string("[s]\nk = v\n")
        result = merge_ini_layers([("file", parser)])
        self.assertEqual(result.config["s"], {"k": "v"})

    def test_output_independent_of_insertion_order(self) -> None:
        first = merge_ini_layers(
            [("a", {"y": {"b": "1", "a": "1"}, "x": {"k": "1"}})]
        )
        second = merge_ini_layers(
            [("a", {"x": {"k": "1"}, "y": {"a": "1", "b": "1"}})]
        )
        self.assertEqual(repr(first), repr(second))
        self.assertEqual(list(first.config), ["x", "y"])
        self.assertEqual(list(first.config["y"]), ["a", "b"])

    def test_inputs_are_not_modified(self) -> None:
        layers = [copy.deepcopy(BASE), copy.deepcopy(SITE)]
        merge_ini_layers(layers)
        self.assertEqual(layers, [BASE, SITE])


class TestProtectedKeys(unittest.TestCase):
    def test_override_is_flagged_and_rejected(self) -> None:
        result = merge_ini_layers([BASE, SITE], [("server", "PORT")])
        self.assertFalse(result.ok)
        self.assertEqual(result.config["server"]["port"], "80")
        self.assertEqual(result.key_provenance["server"]["port"], "base")
        self.assertEqual(result.section_provenance["server"], ("base", "site"))
        self.assertEqual(
            result.violations,
            (OverrideViolation("server", "port", "base", "80", "site", "8080"),),
        )

    def test_first_definition_in_later_layer_is_allowed(self) -> None:
        result = merge_ini_layers([BASE, SITE], [("cache", "ttl")])
        self.assertTrue(result.ok)
        self.assertEqual(result.config["cache"], {"ttl": "60"})

    def test_later_definition_becomes_the_locked_value(self) -> None:
        layers = [("a", {}), ("b", {"s": {"k": "1"}}), ("c", {"s": {"k": "2"}})]
        result = merge_ini_layers(layers, [("s", "k")])
        self.assertEqual(
            result.violations, (OverrideViolation("s", "k", "b", "1", "c", "2"),)
        )

    def test_wildcard_protects_existing_keys_only(self) -> None:
        layers = [
            ("a", {"s": {"k": "1"}, "t": {"k": "1"}}),
            ("b", {"s": {"k": "2", "new": "x"}, "t": {"k": "2"}}),
        ]
        result = merge_ini_layers(layers, [("s", ANY_KEY)])
        self.assertEqual(result.config, {"s": {"k": "1", "new": "x"}, "t": {"k": "2"}})
        self.assertEqual([(v.section, v.key) for v in result.violations], [("s", "k")])

    def test_violations_ordered_by_layer_then_section_then_key(self) -> None:
        layers = [
            ("z", {"b": {"k": "0"}, "a": {"y": "0", "x": "0"}}),
            ("m", {"b": {"k": "1"}, "a": {"y": "1", "x": "1"}}),
            ("c", {"a": {"x": "2"}}),
        ]
        result = merge_ini_layers(layers, (p for p in [("a", ANY_KEY), ("b", "k")]))
        self.assertEqual(
            [(v.rejected_layer, v.section, v.key) for v in result.violations],
            [("m", "a", "x"), ("m", "a", "y"), ("m", "b", "k"), ("c", "a", "x")],
        )

    def test_results_are_frozen(self) -> None:
        result = merge_ini_layers([BASE])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.violations = ()  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assert_raises_for(self, error: type[Exception], cases: list[object]) -> None:
        for case in cases:
            with self.subTest(case=case), self.assertRaises(error):
                merge_ini_layers(case)  # type: ignore[arg-type]

    def test_wrong_types(self) -> None:
        self.assert_raises_for(
            TypeError,
            [
                None,
                "layers",
                {"a": {}},
                [["a", {}]],
                [("a",)],
                [(1, {})],
                [("a", [])],
                [("a", {1: {}})],
                [("a", {"s": "text"})],
                [("a", {"s": {1: "v"}})],
                [("a", {"s": {"k": 1}})],
            ],
        )

    def test_bad_values(self) -> None:
        self.assert_raises_for(
            ValueError,
            [
                [("", {})],
                [("a", {" ": {}})],
                [("a", {"s": {"": "v"}})],
                [("a", {}), ("a", {})],
                [("a", {"s": {"k": "1", "K": "2"}})],
            ],
        )

    def test_bad_protected(self) -> None:
        for protected in (None, "s.k", {"s": "k"}, [["s", "k"]], [("s",)], [("s", 1)]):
            with self.subTest(protected=protected), self.assertRaises(TypeError):
                merge_ini_layers([], protected)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            merge_ini_layers([], [("s", "")])


if __name__ == "__main__":
    unittest.main()
