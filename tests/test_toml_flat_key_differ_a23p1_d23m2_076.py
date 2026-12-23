import unittest

from repo_ready.toml_flat_key_differ_a23p1_d23m2_076 import (
    TomlDiffError,
    diff_toml_keys,
    flatten_toml,
)


class TestFlatten(unittest.TestCase):
    def test_nested(self) -> None:
        self.assertEqual(flatten_toml({"a": {"b": 1, "c": {"d": 2}}, "e": 3}),
                         {"a.b": 1, "a.c.d": 2, "e": 3})

    def test_empty_table_leaf(self) -> None:
        self.assertEqual(flatten_toml({"a": {}}), {"a": {}})

    def test_list_is_leaf(self) -> None:
        self.assertEqual(flatten_toml({"a": [{"x": 1}]}), {"a": [{"x": 1}]})

    def test_non_mapping(self) -> None:
        with self.assertRaises(TomlDiffError):
            flatten_toml([1])  # type: ignore[arg-type]

    def test_bad_keys(self) -> None:
        for bad in ({1: 2}, {"": 1}, {"a.b": 1}, {"a": {"": 1}}):
            with self.assertRaises(TomlDiffError):
                flatten_toml(bad)  # type: ignore[arg-type]


class TestDiff(unittest.TestCase):
    def test_basic(self) -> None:
        d = diff_toml_keys({"a": 1, "b": {"c": 1, "d": 2}, "z": 0},
                           {"a": 2, "b": {"c": 1, "e": 3}, "y": 0})
        self.assertEqual(d.added, ("b.e", "y"))
        self.assertEqual(d.removed, ("b.d", "z"))
        self.assertEqual(d.changed, ("a",))
        self.assertFalse(d.is_empty)

    def test_identical(self) -> None:
        self.assertTrue(diff_toml_keys({"a": {"b": [1]}}, {"a": {"b": [1]}}).is_empty)

    def test_empty_inputs(self) -> None:
        self.assertTrue(diff_toml_keys({}, {}).is_empty)
        self.assertEqual(diff_toml_keys({}, {"a": 1}).added, ("a",))

    def test_type_change_detected(self) -> None:
        self.assertEqual(diff_toml_keys({"a": 1}, {"a": True}).changed, ("a",))
        self.assertEqual(diff_toml_keys({"a": 1}, {"a": 1.0}).changed, ("a",))
        self.assertEqual(diff_toml_keys({"a": [1]}, {"a": [True]}).changed, ("a",))

    def test_table_to_scalar(self) -> None:
        d = diff_toml_keys({"a": {"b": 1}}, {"a": 1})
        self.assertEqual(d.added, ("a",))
        self.assertEqual(d.removed, ("a.b",))

    def test_deterministic_order(self) -> None:
        d = diff_toml_keys({}, {"b": 1, "a": 1, "c": {"x": 1}})
        self.assertEqual(d.added, ("a", "b", "c.x"))

    def test_invalid(self) -> None:
        with self.assertRaises(TomlDiffError):
            diff_toml_keys(None, {})  # type: ignore[arg-type]
        with self.assertRaises(TomlDiffError):
            diff_toml_keys({}, {"a.b": 1})


if __name__ == "__main__":
    unittest.main()
