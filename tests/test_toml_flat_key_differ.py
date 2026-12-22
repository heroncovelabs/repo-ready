import unittest

from repo_ready.toml_flat_key_differ import (
    KeyChange,
    diff_toml_keys,
    flatten_toml,
)


class TestFlatten(unittest.TestCase):
    def test_nested(self) -> None:
        self.assertEqual(flatten_toml({"a": {"b": 1, "c": {"d": 2}}, "e": 3}),
                         {"a.b": 1, "a.c.d": 2, "e": 3})

    def test_empty_table_and_list_are_leaves(self) -> None:
        self.assertEqual(flatten_toml({"a": {}, "b": [{"x": 1}]}),
                         {"a": {}, "b": [{"x": 1}]})

    def test_dotted_key_part_quoted(self) -> None:
        self.assertEqual(flatten_toml({"a.b": {"c": 1}, "a": {"b": {"c": 2}}}),
                         {'"a.b".c': 1, "a.b.c": 2})

    def test_escapes(self) -> None:
        self.assertEqual(flatten_toml({'q"': 1, "": 2}), {'"q\\""': 1, '""': 2})

    def test_invalid(self) -> None:
        with self.assertRaises(TypeError):
            flatten_toml([])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            flatten_toml({1: 2})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            flatten_toml({"a": {1: 2}})


class TestDiff(unittest.TestCase):
    def test_identical(self) -> None:
        d = diff_toml_keys({"a": {"b": 1}}, {"a": {"b": 1}})
        self.assertTrue(d.is_empty)

    def test_added_removed_changed_sorted(self) -> None:
        before = {"z": 1, "a": {"x": 1, "y": 2}, "k": "s"}
        after = {"a": {"x": 5, "w": 0}, "k": "s", "b": 1}
        d = diff_toml_keys(before, after)
        self.assertEqual(d.added, ("a.w", "b"))
        self.assertEqual(d.removed, ("a.y", "z"))
        self.assertEqual(d.changed, (KeyChange("a.x", 1, 5),))
        self.assertFalse(d.is_empty)

    def test_type_strict(self) -> None:
        d = diff_toml_keys({"a": 1, "b": 1, "c": [1]}, {"a": 1.0, "b": True, "c": [True]})
        self.assertEqual([c.key for c in d.changed], ["a", "b", "c"])

    def test_list_change(self) -> None:
        d = diff_toml_keys({"a": [1, 2]}, {"a": [1, 3]})
        self.assertEqual(d.changed, (KeyChange("a", [1, 2], [1, 3]),))
        self.assertTrue(diff_toml_keys({"a": [1, 2]}, {"a": [1, 2]}).is_empty)

    def test_array_of_tables(self) -> None:
        self.assertTrue(diff_toml_keys({"s": [{"x": 1}]}, {"s": [{"x": 1}]}).is_empty)
        d = diff_toml_keys({"s": [{"x": 1}]}, {"s": [{"x": True}]})
        self.assertEqual([c.key for c in d.changed], ["s"])

    def test_table_to_scalar(self) -> None:
        d = diff_toml_keys({"a": {"b": 1}}, {"a": 5})
        self.assertEqual(d.added, ("a",))
        self.assertEqual(d.removed, ("a.b",))

    def test_empty_inputs(self) -> None:
        d = diff_toml_keys({}, {"a": 1})
        self.assertEqual(d.added, ("a",))
        self.assertTrue(diff_toml_keys({}, {}).is_empty)

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            diff_toml_keys(None, {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_toml_keys({}, "x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
