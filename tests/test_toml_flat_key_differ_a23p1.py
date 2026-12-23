import copy
import unittest

from repo_ready.toml_flat_key_differ_a23p1 import (
    CHANGE_KINDS,
    FlatKeyChange,
    diffTomlFlatKeys,
    flattenTomlKeys,
)


BASE = {
    "project": {"name": "demo", "version": "1.0"},
    "tool": {"lint": {"strict": True, "level": 2}, "fmt": {"width": 88}},
    "title": "x",
}


class TestFlatten(unittest.TestCase):
    def test_nested_tables_are_expanded(self) -> None:
        self.assertEqual(
            flattenTomlKeys(BASE),
            {
                "project.name": "demo",
                "project.version": "1.0",
                "tool.lint.strict": True,
                "tool.lint.level": 2,
                "tool.fmt.width": 88,
                "title": "x",
            },
        )

    def test_empty_table_is_a_leaf(self) -> None:
        self.assertEqual(flattenTomlKeys({"a": {}, "b": 1}), {"a": {}, "b": 1})

    def test_arrays_and_empty_document(self) -> None:
        self.assertEqual(flattenTomlKeys({"a": {"list": [1, 2]}}), {"a.list": [1, 2]})
        self.assertEqual(flattenTomlKeys({}), {})

    def test_result_is_a_new_dict(self) -> None:
        flat = flattenTomlKeys(BASE)
        flat["title"] = "changed"
        self.assertEqual(BASE["title"], "x")

    def test_dotted_key_colliding_with_nested_path_raises(self) -> None:
        with self.assertRaises(ValueError):
            flattenTomlKeys({"a.b": 1, "a": {"b": 2}})

    def test_empty_key_or_segment_raises(self) -> None:
        for bad in ({"": 1}, {".a": 1}, {"a.": 1}, {"a..b": 1}, {"a": {"": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                flattenTomlKeys(bad)

    def test_non_string_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            flattenTomlKeys({1: "x"})

    def test_non_mapping_raises_type_error(self) -> None:
        for bad in ([], "text", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                flattenTomlKeys(bad)


class TestDiff(unittest.TestCase):
    def test_identical_mappings(self) -> None:
        self.assertEqual(diffTomlFlatKeys(BASE, copy.deepcopy(BASE)), [])

    def test_two_empty_mappings(self) -> None:
        self.assertEqual(diffTomlFlatKeys({}, {}), [])

    def test_added_key(self) -> None:
        after = copy.deepcopy(BASE)
        after["tool"]["lint"]["extra"] = "on"
        self.assertEqual(
            diffTomlFlatKeys(BASE, after),
            [FlatKeyChange("added", "tool.lint.extra", None, "on")],
        )

    def test_removed_key(self) -> None:
        after = copy.deepcopy(BASE)
        del after["tool"]["fmt"]
        self.assertEqual(
            diffTomlFlatKeys(BASE, after),
            [FlatKeyChange("removed", "tool.fmt.width", 88, None)],
        )

    def test_changed_value(self) -> None:
        after = copy.deepcopy(BASE)
        after["project"]["version"] = "2.0"
        self.assertEqual(
            diffTomlFlatKeys(BASE, after),
            [FlatKeyChange("changed", "project.version", "1.0", "2.0")],
        )

    def test_whole_table_replaced_by_scalar(self) -> None:
        after = {"project": {"name": "demo", "version": "1.0"},
                 "tool": "none", "title": "x"}
        self.assertEqual(
            [(c.kind, c.key) for c in diffTomlFlatKeys(BASE, after)],
            [
                ("added", "tool"),
                ("removed", "tool.fmt.width"),
                ("removed", "tool.lint.level"),
                ("removed", "tool.lint.strict"),
            ],
        )

    def test_empty_table_to_value_is_changed(self) -> None:
        self.assertEqual(
            diffTomlFlatKeys({"a": {}}, {"a": 1}),
            [FlatKeyChange("changed", "a", {}, 1)],
        )

    def test_type_sensitive_comparison(self) -> None:
        for before, after in ((1, 1.0), (1, True), (0, False), ("1", 1)):
            with self.subTest(before=before, after=after):
                changes = diffTomlFlatKeys({"k": before}, {"k": after})
                self.assertEqual(changes, [FlatKeyChange("changed", "k", before, after)])

    def test_arrays_compared_element_by_element(self) -> None:
        self.assertEqual(
            diffTomlFlatKeys({"a": [1, 2]}, {"a": [1, 2]}), []
        )
        self.assertEqual(
            diffTomlFlatKeys({"a": [1, 2]}, {"a": [2, 1]}),
            [FlatKeyChange("changed", "a", [1, 2], [2, 1])],
        )
        self.assertEqual(
            diffTomlFlatKeys({"a": [1]}, {"a": [1, 1]}),
            [FlatKeyChange("changed", "a", [1], [1, 1])],
        )
        self.assertEqual(
            diffTomlFlatKeys({"a": [1]}, {"a": [True]}),
            [FlatKeyChange("changed", "a", [1], [True])],
        )

    def test_sorted_by_dotted_key(self) -> None:
        before = {"z": 1, "m": {"b": 1, "a": 1}}
        after = {"a": 1, "m": {"b": 2}}
        self.assertEqual(
            [(c.kind, c.key) for c in diffTomlFlatKeys(before, after)],
            [
                ("added", "a"),
                ("removed", "m.a"),
                ("changed", "m.b"),
                ("removed", "z"),
            ],
        )

    def test_order_independent_of_insertion(self) -> None:
        before = {"x": 1, "y": 2}
        after = {"y": 3, "x": 4}
        reordered = {"y": 3, "x": 4}
        self.assertEqual(
            diffTomlFlatKeys(before, after), diffTomlFlatKeys(before, reordered)
        )

    def test_inputs_not_mutated(self) -> None:
        before = copy.deepcopy(BASE)
        after = {"title": "y"}
        diffTomlFlatKeys(before, after)
        self.assertEqual(before, BASE)
        self.assertEqual(after, {"title": "y"})

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            diffTomlFlatKeys([], {})
        with self.assertRaises(TypeError):
            diffTomlFlatKeys({}, None)
        with self.assertRaises(ValueError):
            diffTomlFlatKeys({"a..b": 1}, {})
        with self.assertRaises(ValueError):
            diffTomlFlatKeys({}, {"a.b": 1, "a": {"b": 1}})


class TestChangeObject(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(CHANGE_KINDS, ("added", "removed", "changed"))

    def test_to_dict(self) -> None:
        change = FlatKeyChange("changed", "a.b", 1, 2)
        self.assertEqual(
            change.to_dict(),
            {"kind": "changed", "key": "a.b", "before": 1, "after": 2},
        )

    def test_is_frozen(self) -> None:
        change = FlatKeyChange("added", "a", None, 1)
        with self.assertRaises(Exception):
            change.key = "b"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
