import unittest

from repo_ready.ini_section_merger_n23p1 import (
    LOCK_ALL,
    MergeResult,
    OverrideViolation,
    merge_ini_layers,
)


class TestMergeHappyPaths(unittest.TestCase):
    def test_later_layer_overrides_and_records_provenance(self) -> None:
        result = merge_ini_layers(
            [
                ("defaults", {"server": {"port": "8080", "host": "localhost"}}),
                ("site", {"server": {"port": "9090"}, "log": {"level": "info"}}),
            ]
        )
        self.assertEqual(
            result.sections,
            {"server": {"port": "9090", "host": "localhost"}, "log": {"level": "info"}},
        )
        self.assertEqual(
            result.provenance,
            {"server": {"port": "site", "host": "defaults"}, "log": {"level": "site"}},
        )
        self.assertEqual(result.section_layers, {"server": ("defaults", "site"), "log": ("site",)})
        self.assertEqual(result.violations, ())
        self.assertTrue(result.ok)

    def test_three_layers_last_wins(self) -> None:
        result = merge_ini_layers(
            [
                ("a", {"s": {"k": "1"}}),
                ("b", {"s": {"k": "2"}}),
                ("c", {"s": {"k": "3"}}),
            ]
        )
        self.assertEqual(result.sections, {"s": {"k": "3"}})
        self.assertEqual(result.provenance, {"s": {"k": "c"}})
        self.assertEqual(result.section_layers, {"s": ("a", "b", "c")})

    def test_order_follows_first_introduction(self) -> None:
        result = merge_ini_layers(
            [
                ("a", {"zeta": {"y": "1", "b": "2"}}),
                ("b", {"alpha": {"x": "1"}, "zeta": {"a": "3", "y": "4"}}),
            ]
        )
        self.assertEqual(list(result.sections), ["zeta", "alpha"])
        self.assertEqual(list(result.sections["zeta"]), ["y", "b", "a"])
        self.assertEqual(list(result.provenance["zeta"]), ["y", "b", "a"])

    def test_deterministic_across_runs(self) -> None:
        layers = [
            ("a", {"s": {"k": "1", "j": "2"}, "t": {"x": "y"}}),
            ("b", {"s": {"k": "3"}}),
        ]
        locked = {"s": ["k"]}
        self.assertEqual(merge_ini_layers(layers, locked), merge_ini_layers(layers, locked))

    def test_keys_normalised_sections_stripped(self) -> None:
        result = merge_ini_layers(
            [
                ("a", {" Server ": {" Port ": "1"}}),
                ("b", {"Server": {"PORT": "2"}, "server": {"port": "3"}}),
            ]
        )
        self.assertEqual(result.sections, {"Server": {"port": "2"}, "server": {"port": "3"}})
        self.assertEqual(result.provenance["Server"], {"port": "b"})

    def test_values_kept_verbatim(self) -> None:
        result = merge_ini_layers([("a", {"s": {"k": "  spaced value  "}})])
        self.assertEqual(result.sections["s"]["k"], "  spaced value  ")

    def test_inputs_not_mutated(self) -> None:
        base = {"s": {"k": "1"}}
        override = {"s": {"k": "2"}}
        result = merge_ini_layers([("a", base), ("b", override)])
        self.assertEqual(base, {"s": {"k": "1"}})
        self.assertEqual(override, {"s": {"k": "2"}})
        result.sections["s"]["k"] = "changed"
        self.assertEqual(base["s"]["k"], "1")


class TestMergeEdgeCases(unittest.TestCase):
    def test_no_layers(self) -> None:
        self.assertEqual(merge_ini_layers([]), MergeResult())

    def test_empty_section_is_recorded(self) -> None:
        result = merge_ini_layers([("a", {"empty": {}})])
        self.assertEqual(result.sections, {"empty": {}})
        self.assertEqual(result.provenance, {"empty": {}})
        self.assertEqual(result.section_layers, {"empty": ("a",)})

    def test_restating_same_value_keeps_original_provenance(self) -> None:
        result = merge_ini_layers([("a", {"s": {"k": "1"}}), ("b", {"s": {"k": "1"}})])
        self.assertEqual(result.provenance, {"s": {"k": "a"}})
        self.assertEqual(result.section_layers, {"s": ("a", "b")})

    def test_tuple_of_layers_accepted(self) -> None:
        result = merge_ini_layers((("a", {"s": {"k": "1"}}),))
        self.assertEqual(result.sections, {"s": {"k": "1"}})

    def test_empty_string_value_allowed(self) -> None:
        result = merge_ini_layers([("a", {"s": {"k": "x"}}), ("b", {"s": {"k": ""}})])
        self.assertEqual(result.sections, {"s": {"k": ""}})
        self.assertEqual(result.provenance, {"s": {"k": "b"}})


class TestLockedKeys(unittest.TestCase):
    def test_locked_key_override_flagged_and_rejected(self) -> None:
        result = merge_ini_layers(
            [
                ("base", {"security": {"tls": "on", "ciphers": "modern"}}),
                ("user", {"security": {"tls": "off", "ciphers": "legacy"}}),
            ],
            locked={"security": ["tls"]},
        )
        self.assertEqual(result.sections, {"security": {"tls": "on", "ciphers": "legacy"}})
        self.assertEqual(result.provenance, {"security": {"tls": "base", "ciphers": "user"}})
        self.assertFalse(result.ok)
        self.assertEqual(
            result.violations,
            (
                OverrideViolation(
                    section="security",
                    key="tls",
                    locked_by="base",
                    attempted_by="user",
                    kept_value="on",
                    rejected_value="off",
                ),
            ),
        )

    def test_locked_key_first_set_by_later_layer_is_allowed(self) -> None:
        result = merge_ini_layers(
            [("base", {"security": {}}), ("user", {"security": {"tls": "off"}})],
            locked={"security": ["tls"]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.sections, {"security": {"tls": "off"}})

    def test_locked_key_same_value_is_not_violation(self) -> None:
        result = merge_ini_layers(
            [("a", {"s": {"k": "1"}}), ("b", {"s": {"k": "1"}})],
            locked={"s": ["k"]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.provenance, {"s": {"k": "a"}})

    def test_lock_all_locks_every_key_in_section(self) -> None:
        result = merge_ini_layers(
            [
                ("a", {"s": {"x": "1", "y": "2"}, "t": {"x": "1"}}),
                ("b", {"s": {"x": "9", "y": "8", "z": "7"}, "t": {"x": "9"}}),
            ],
            locked={"s": [LOCK_ALL]},
        )
        self.assertEqual(result.sections, {"s": {"x": "1", "y": "2", "z": "7"}, "t": {"x": "9"}})
        self.assertEqual([(v.section, v.key) for v in result.violations], [("s", "x"), ("s", "y")])

    def test_locked_names_are_normalised(self) -> None:
        result = merge_ini_layers(
            [("a", {"s": {"key": "1"}}), ("b", {"s": {"KEY": "2"}})],
            locked={" s ": [" Key "]},
        )
        self.assertEqual(result.sections, {"s": {"key": "1"}})
        self.assertEqual(len(result.violations), 1)

    def test_locked_lock_survives_multiple_attempts_in_layer_order(self) -> None:
        result = merge_ini_layers(
            [
                ("a", {"s": {"k": "1"}}),
                ("b", {"s": {"k": "2"}}),
                ("c", {"s": {"k": "3"}}),
            ],
            locked={"s": ("k",)},
        )
        self.assertEqual(result.sections, {"s": {"k": "1"}})
        self.assertEqual([v.attempted_by for v in result.violations], ["b", "c"])
        self.assertEqual({v.locked_by for v in result.violations}, {"a"})

    def test_locked_for_unknown_section_is_harmless(self) -> None:
        result = merge_ini_layers(
            [("a", {"s": {"k": "1"}}), ("b", {"s": {"k": "2"}})],
            locked={"other": ["k"]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.sections, {"s": {"k": "2"}})


class TestInvalidInput(unittest.TestCase):
    def test_layers_must_be_sequence(self) -> None:
        for bad in (None, "layers", {"a": {}}, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_ini_layers(bad)  # type: ignore[arg-type]

    def test_layer_must_be_pair_tuple(self) -> None:
        for bad in (["a", {}], ("a",), ("a", {}, "extra"), "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_ini_layers([bad])  # type: ignore[list-item]

    def test_layer_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([(1, {})])  # type: ignore[list-item]

    def test_layer_name_must_not_be_blank(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            merge_ini_layers([("  ", {})])

    def test_duplicate_layer_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate layer name 'a'"):
            merge_ini_layers([("a", {}), ("a", {})])

    def test_sections_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([("a", [("s", {})])])  # type: ignore[list-item]

    def test_section_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([("a", {1: {}})])  # type: ignore[dict-item]

    def test_section_name_must_not_be_blank(self) -> None:
        with self.assertRaisesRegex(ValueError, "section name must not be empty"):
            merge_ini_layers([("a", {" ": {}})])

    def test_duplicate_section_after_stripping(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate section 's'"):
            merge_ini_layers([("a", {"s": {}, " s": {}})])

    def test_entries_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([("a", {"s": ["k=v"]})])  # type: ignore[dict-item]

    def test_key_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([("a", {"s": {1: "v"}})])  # type: ignore[dict-item]

    def test_key_must_not_be_blank(self) -> None:
        with self.assertRaisesRegex(ValueError, "key must not be empty"):
            merge_ini_layers([("a", {"s": {"  ": "v"}})])

    def test_duplicate_key_after_normalisation(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate key 'port'"):
            merge_ini_layers([("a", {"s": {"Port": "1", "port": "2"}})])

    def test_value_must_be_string(self) -> None:
        for bad in (1, None, True, ["x"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "value must be a string"):
                merge_ini_layers([("a", {"s": {"k": bad}})])  # type: ignore[dict-item]

    def test_locked_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([], locked=[("s", ["k"])])  # type: ignore[arg-type]

    def test_locked_keys_must_be_non_string_iterable(self) -> None:
        for bad in ("k", b"k", 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                merge_ini_layers([], locked={"s": bad})  # type: ignore[dict-item]

    def test_locked_key_names_validated(self) -> None:
        with self.assertRaises(TypeError):
            merge_ini_layers([], locked={"s": [1]})  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            merge_ini_layers([], locked={"s": [""]})
        with self.assertRaises(ValueError):
            merge_ini_layers([], locked={"": ["k"]})


if __name__ == "__main__":
    unittest.main()
