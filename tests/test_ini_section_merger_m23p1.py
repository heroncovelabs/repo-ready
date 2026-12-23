import unittest

from repo_ready.ini_section_merger_m23p1 import IniMergeError, merge_ini_layers


class TestMerge(unittest.TestCase):
    def test_basic_override_and_provenance(self) -> None:
        r = merge_ini_layers(
            [{"a": {"x": "1", "y": "2"}}, {"a": {"y": "3"}, "b": {"z": "9"}}],
            ["base", "env"],
        )
        self.assertEqual(r.merged, {"a": {"x": "1", "y": "3"}, "b": {"z": "9"}})
        self.assertEqual(r.provenance, {"a": {"x": "base", "y": "env"}, "b": {"z": "env"}})
        self.assertEqual(r.violations, ())

    def test_default_names_and_empty(self) -> None:
        r = merge_ini_layers([{"a": {"x": "1"}}])
        self.assertEqual(r.provenance["a"]["x"], "layer0")
        self.assertEqual(merge_ini_layers([]).merged, {})

    def test_empty_section_kept_and_sorted(self) -> None:
        r = merge_ini_layers([{"b": {}, "a": {"k": "v"}}])
        self.assertEqual(list(r.merged), ["a", "b"])

    def test_locked_violation(self) -> None:
        r = merge_ini_layers(
            [{"a": {"x": "1"}}, {"a": {"x": "2"}}],
            ["base", "env"],
            locked={"a": ["x"]},
        )
        self.assertEqual(r.merged["a"]["x"], "1")
        self.assertEqual(r.provenance["a"]["x"], "base")
        v = r.violations[0]
        self.assertEqual((v.section, v.key, v.owner_layer, v.attempted_layer), ("a", "x", "base", "env"))
        self.assertEqual((v.kept_value, v.rejected_value), ("1", "2"))

    def test_locked_first_set_allowed_and_other_keys_free(self) -> None:
        r = merge_ini_layers([{"a": {"y": "1"}}, {"a": {"x": "2", "y": "3"}}], locked={"a": ["x"]})
        self.assertEqual(r.merged["a"], {"x": "2", "y": "3"})
        self.assertEqual(r.violations, ())

    def test_lock_is_section_specific(self) -> None:
        r = merge_ini_layers([{"b": {"x": "1"}}, {"b": {"x": "2"}}], locked={"a": ["x"]})
        self.assertEqual(r.merged["b"]["x"], "2")

    def test_same_value_still_flagged(self) -> None:
        r = merge_ini_layers([{"a": {"x": "1"}}, {"a": {"x": "1"}}], locked={"a": ["x"]})
        self.assertEqual(len(r.violations), 1)

    def test_inputs_not_mutated(self) -> None:
        l0 = {"a": {"x": "1"}}
        merge_ini_layers([l0, {"a": {"x": "2"}}])
        self.assertEqual(l0, {"a": {"x": "1"}})

    def test_invalid_inputs(self) -> None:
        bad = [
            lambda: merge_ini_layers("abc"),
            lambda: merge_ini_layers([["a"]]),
            lambda: merge_ini_layers([{"a": "x"}]),
            lambda: merge_ini_layers([{"a": {"k": 1}}]),
            lambda: merge_ini_layers([{"": {"k": "v"}}]),
            lambda: merge_ini_layers([{"a": {" ": "v"}}]),
            lambda: merge_ini_layers([{}], ["a", "b"]),
            lambda: merge_ini_layers([{}, {}], ["a", "a"]),
            lambda: merge_ini_layers([{}], [""]),
            lambda: merge_ini_layers([{}], locked={"a": "x"}),
            lambda: merge_ini_layers([{}], locked={"a": [""]}),
            lambda: merge_ini_layers([{}], locked=["a"]),  # type: ignore[arg-type]
        ]
        for call in bad:
            with self.assertRaises(IniMergeError):
                call()


if __name__ == "__main__":
    unittest.main()
