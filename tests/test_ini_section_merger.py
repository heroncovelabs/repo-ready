import configparser
import json
import unittest

from repo_ready.ini_section_merger import (
    WILDCARD,
    MergeResult,
    OverrideViolation,
    merge_ini_layers,
)


class TestMergeHappyPath(unittest.TestCase):
    def test_later_layers_override_and_provenance_is_tracked(self) -> None:
        result = merge_ini_layers(
            [
                ("defaults", {"server": {"port": "8080", "host": "localhost"}, "log": {"level": "info"}}),
                ("site", {"server": {"port": "9090"}}),
                ("user", {"log": {"level": "debug"}, "extra": {"flag": "on"}}),
            ]
        )
        self.assertEqual(
            result.sections,
            {
                "extra": {"flag": "on"},
                "log": {"level": "debug"},
                "server": {"host": "localhost", "port": "9090"},
            },
        )
        self.assertEqual(
            result.provenance,
            {
                "extra": {"flag": "user"},
                "log": {"level": "user"},
                "server": {"host": "defaults", "port": "site"},
            },
        )
        self.assertEqual(
            result.section_layers,
            {"extra": ["user"], "log": ["defaults", "user"], "server": ["defaults", "site"]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.violations, [])

    def test_output_is_sorted_regardless_of_input_order(self) -> None:
        result = merge_ini_layers([("base", {"zeta": {"b": "2", "a": "1"}, "alpha": {"y": "1", "x": "0"}})])
        self.assertEqual(list(result.sections), ["alpha", "zeta"])
        self.assertEqual(list(result.sections["zeta"]), ["a", "b"])
        self.assertEqual(list(result.provenance["alpha"]), ["x", "y"])

    def test_merge_is_deterministic(self) -> None:
        layers = [("a", {"s": {"k": "1", "j": "2"}}), ("b", {"s": {"k": "3"}, "t": {"m": "4"}})]
        first = merge_ini_layers(layers, locked={"s": ["k"]})
        second = merge_ini_layers(layers, locked={"s": ["k"]})
        self.assertEqual(json.dumps(first.to_dict()), json.dumps(second.to_dict()))

    def test_keys_are_case_insensitive_sections_case_sensitive(self) -> None:
        result = merge_ini_layers(
            [("base", {"Server": {"Port": "1"}}), ("site", {"Server": {"PORT": "2"}, "server": {"port": "3"}})]
        )
        self.assertEqual(result.sections, {"Server": {"port": "2"}, "server": {"port": "3"}})
        self.assertEqual(result.provenance["Server"], {"port": "site"})

    def test_accepts_configparser_sections(self) -> None:
        parser = configparser.ConfigParser()
        parser.read_string("[db]\nhost = example\nport = 5432\n")
        config = {name: dict(parser[name]) for name in parser.sections()}
        result = merge_ini_layers([("file", config), ("env", {"db": {"port": "6543"}})])
        self.assertEqual(result.sections, {"db": {"host": "example", "port": "6543"}})
        self.assertEqual(result.provenance, {"db": {"host": "file", "port": "env"}})

    def test_inputs_are_not_mutated(self) -> None:
        base = {"s": {"k": "1"}}
        override = {"s": {"k": "2"}}
        result = merge_ini_layers([("base", base), ("over", override)])
        result.sections["s"]["k"] = "changed"
        self.assertEqual(base, {"s": {"k": "1"}})
        self.assertEqual(override, {"s": {"k": "2"}})

    def test_to_dict_is_json_serialisable(self) -> None:
        result = merge_ini_layers(
            [("base", {"s": {"k": "1"}}), ("over", {"s": {"k": "2"}})],
            locked={"s": ["k"]},
        )
        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["sections"], {"s": {"k": "1"}})
        self.assertEqual(payload["provenance"], {"s": {"k": "base"}})
        self.assertEqual(payload["section_layers"], {"s": ["base", "over"]})
        self.assertEqual(
            payload["violations"],
            [
                {
                    "section": "s",
                    "key": "k",
                    "locked_by": "base",
                    "attempted_by": "over",
                    "kept_value": "1",
                    "rejected_value": "2",
                }
            ],
        )


class TestMergeEdgeCases(unittest.TestCase):
    def test_no_layers_yields_empty_result(self) -> None:
        result = merge_ini_layers([])
        self.assertEqual(result, MergeResult())
        self.assertTrue(result.ok)

    def test_empty_section_is_kept(self) -> None:
        result = merge_ini_layers([("base", {"empty": {}})])
        self.assertEqual(result.sections, {"empty": {}})
        self.assertEqual(result.provenance, {"empty": {}})
        self.assertEqual(result.section_layers, {"empty": ["base"]})

    def test_empty_string_value_is_a_real_value(self) -> None:
        result = merge_ini_layers([("base", {"s": {"k": "1"}}), ("over", {"s": {"k": ""}})])
        self.assertEqual(result.sections, {"s": {"k": ""}})
        self.assertEqual(result.provenance, {"s": {"k": "over"}})

    def test_layers_may_be_a_tuple(self) -> None:
        result = merge_ini_layers((("base", {"s": {"k": "1"}}),))
        self.assertEqual(result.sections, {"s": {"k": "1"}})


class TestLockedKeys(unittest.TestCase):
    def test_locked_override_is_rejected_and_flagged(self) -> None:
        result = merge_ini_layers(
            [
                ("defaults", {"security": {"tls": "required", "cipher": "modern"}}),
                ("user", {"security": {"tls": "off", "cipher": "legacy"}}),
            ],
            locked={"security": ["tls"]},
        )
        self.assertEqual(result.sections, {"security": {"cipher": "legacy", "tls": "required"}})
        self.assertEqual(result.provenance, {"security": {"cipher": "user", "tls": "defaults"}})
        self.assertFalse(result.ok)
        self.assertEqual(
            result.violations,
            [OverrideViolation("security", "tls", "defaults", "user", "required", "off")],
        )

    def test_first_setter_of_locked_key_wins(self) -> None:
        result = merge_ini_layers(
            [("base", {"other": {"x": "1"}}), ("site", {"s": {"k": "site"}}), ("user", {"s": {"k": "user"}})],
            locked={"s": ["k"]},
        )
        self.assertEqual(result.sections["s"], {"k": "site"})
        self.assertEqual(result.violations[0].locked_by, "site")
        self.assertEqual(result.violations[0].attempted_by, "user")

    def test_restating_same_value_is_not_a_violation(self) -> None:
        result = merge_ini_layers(
            [("base", {"s": {"k": "1"}}), ("over", {"s": {"k": "1"}})],
            locked={"s": ["k"]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.provenance, {"s": {"k": "base"}})

    def test_wildcard_locks_whole_section(self) -> None:
        result = merge_ini_layers(
            [("base", {"s": {"a": "1", "b": "2"}}), ("over", {"s": {"a": "x", "b": "y", "c": "3"}})],
            locked={"s": [WILDCARD]},
        )
        self.assertEqual(result.sections, {"s": {"a": "1", "b": "2", "c": "3"}})
        self.assertEqual([(v.key, v.rejected_value) for v in result.violations], [("a", "x"), ("b", "y")])

    def test_lock_does_not_apply_to_other_sections(self) -> None:
        result = merge_ini_layers(
            [("base", {"s": {"k": "1"}, "t": {"k": "1"}}), ("over", {"s": {"k": "2"}, "t": {"k": "2"}})],
            locked={"s": ["k"]},
        )
        self.assertEqual(result.sections, {"s": {"k": "1"}, "t": {"k": "2"}})
        self.assertEqual(len(result.violations), 1)

    def test_locked_key_names_are_case_insensitive(self) -> None:
        result = merge_ini_layers(
            [("base", {"s": {"Key": "1"}}), ("over", {"s": {"KEY": "2"}})],
            locked={"s": ["kEy"]},
        )
        self.assertEqual(result.sections, {"s": {"key": "1"}})
        self.assertEqual(result.violations[0].key, "key")

    def test_violations_follow_layer_then_section_then_key_order(self) -> None:
        result = merge_ini_layers(
            [
                ("base", {"b": {"z": "1", "y": "1"}, "a": {"k": "1"}}),
                ("mid", {"b": {"z": "2", "y": "2"}, "a": {"k": "2"}}),
                ("top", {"a": {"k": "3"}}),
            ],
            locked={"a": ["k"], "b": [WILDCARD]},
        )
        self.assertEqual(
            [(v.attempted_by, v.section, v.key) for v in result.violations],
            [("mid", "a", "k"), ("mid", "b", "y"), ("mid", "b", "z"), ("top", "a", "k")],
        )
        self.assertTrue(all(v.locked_by == "base" for v in result.violations))

    def test_lock_on_key_never_set_is_harmless(self) -> None:
        result = merge_ini_layers([("base", {"s": {"k": "1"}})], locked={"s": ["missing"], "ghost": ["k"]})
        self.assertTrue(result.ok)
        self.assertEqual(result.sections, {"s": {"k": "1"}})


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_a_sequence(self) -> None:
        for bad in ("layers", b"layers", {"base": {}}, None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_ini_layers(bad)  # type: ignore[arg-type]

    def test_layer_must_be_a_pair(self) -> None:
        for bad in (["base", {}], ("base",), ("base", {}, "extra"), "base"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_ini_layers([bad])  # type: ignore[list-item]

    def test_layer_name_must_be_non_empty_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([(1, {})])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_ini_layers([("  ", {})])

    def test_duplicate_layer_names_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate layer name 'base'"):
            merge_ini_layers([("base", {}), ("base", {})])

    def test_layer_config_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "layer 'base' must be a mapping"):
            merge_ini_layers([("base", [("s", {})])])  # type: ignore[list-item]

    def test_section_must_be_mapping_with_valid_name(self) -> None:
        with self.assertRaisesRegex(TypeError, "section 's' in layer 'base' must be a mapping"):
            merge_ini_layers([("base", {"s": "k=v"})])  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            merge_ini_layers([("base", {1: {}})])  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            merge_ini_layers([("base", {"": {}})])

    def test_key_must_be_non_empty_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([("base", {"s": {2: "v"}})])  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            merge_ini_layers([("base", {"s": {"": "v"}})])

    def test_value_must_be_string(self) -> None:
        for bad in (None, 1, True, ["x"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, r"value of s\.k in layer 'base'"):
                merge_ini_layers([("base", {"s": {"k": bad}})])  # type: ignore[dict-item]

    def test_case_colliding_keys_in_one_section_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'port'"):
            merge_ini_layers([("base", {"s": {"Port": "1", "port": "2"}})])

    def test_locked_must_be_mapping_of_key_iterables(self) -> None:
        layers = [("base", {"s": {"k": "1"}})]
        with self.assertRaises(TypeError):
            merge_ini_layers(layers, locked=["s"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            merge_ini_layers(layers, locked={"s": "k"})
        with self.assertRaises(TypeError):
            merge_ini_layers(layers, locked={"s": 5})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            merge_ini_layers(layers, locked={"s": [5]})  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_ini_layers(layers, locked={"s": [""]})
        with self.assertRaises(ValueError):
            merge_ini_layers(layers, locked={"": ["k"]})


if __name__ == "__main__":
    unittest.main()
