"""Tests for repo_ready.toml_flat_key_differ_n23p1."""

from __future__ import annotations

import tomllib
import unittest

from repo_ready.toml_flat_key_differ_n23p1 import (
    TomlKeyDiff,
    diff_toml_flat_keys,
    flatten_toml_keys,
)


def _diff(before: str, after: str) -> TomlKeyDiff:
    return diff_toml_flat_keys(tomllib.loads(before), tomllib.loads(after))


class FlattenTests(unittest.TestCase):
    def test_nested_tables_become_sorted_dotted_keys(self) -> None:
        document = tomllib.loads('z = 1\n[tool.x]\ny = "v"\n[a]\nb = true\n')
        flat = flatten_toml_keys(document)
        self.assertEqual(list(flat), ["a.b", "tool.x.y", "z"])
        self.assertEqual(flat["tool.x.y"], "v")

    def test_arrays_and_empty_tables_are_leaves(self) -> None:
        document = tomllib.loads("a = [1]\n[empty]\n[[items]]\nn = 1\n")
        self.assertEqual(
            flatten_toml_keys(document), {"a": [1], "empty": {}, "items": [{"n": 1}]}
        )

    def test_empty_document(self) -> None:
        self.assertEqual(flatten_toml_keys({}), {})

    def test_non_bare_segments_are_quoted_and_round_trip(self) -> None:
        keys = ["a.b", "", "sp ace", 'q"uote', "back\\slash", "nl\n", "\x01\x7f", "é"]
        for key in keys:
            with self.subTest(key=key):
                (flat,) = flatten_toml_keys({key: 1})
                self.assertEqual(tomllib.loads(f"{flat} = 1"), {key: 1})

    def test_quoted_dot_does_not_collide_with_nesting(self) -> None:
        flat = flatten_toml_keys({"a.b": 1, "a": {"b": 2}})
        self.assertEqual(flat, {'"a.b"': 1, "a.b": 2})

    def test_very_deep_nesting(self) -> None:
        document: dict[str, object] = {"k": 1}
        for _ in range(5000):
            document = {"k": document}
        self.assertEqual(list(flatten_toml_keys(document)), [".".join("k" * 5001)])


class DiffTests(unittest.TestCase):
    def test_added_removed_and_changed_are_sorted(self) -> None:
        before = "keep = 1\nz_old = 1\na_old = 1\n[t]\ny = 1\nx = 1\n"
        after = "keep = 1\nz_new = 1\na_new = 1\n[t]\ny = 2\nx = 2\n"
        self.assertEqual(
            _diff(before, after),
            TomlKeyDiff(
                added=("a_new", "z_new"),
                removed=("a_old", "z_old"),
                changed=("t.x", "t.y"),
            ),
        )

    def test_identical_documents_ignore_layout_and_order(self) -> None:
        before = "[t]\na = 1\nb = [{x = 1, y = 2}]\n"
        after = "t.b = [{y = 2, x = 1}]\nt.a = 1\n"
        self.assertEqual(_diff(before, after), TomlKeyDiff())

    def test_type_and_order_differences_are_changes(self) -> None:
        cases = [
            ("1", "1.0"),
            ("1", "true"),
            ("1", '"1"'),
            ("[1, 2]", "[2, 1]"),
            ("[1]", "[1, 2]"),
            ("[1]", "[true]"),
            ("[{x = 1}]", "[{x = 1.0}]"),
            ("[{x = 1}]", "[{y = 1}]"),
            ("1979-05-27", "1979-05-27T00:00:00"),
            ("1979-05-27T07:00:00Z", "1979-05-27T08:00:00+01:00"),
            ("1979-05-27T07:00:00", "1979-05-27T07:00:00Z"),
            ("{}", "[]"),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                result = _diff(f"v = {old}", f"v = {new}")
                self.assertEqual(result, TomlKeyDiff(changed=("v",)))

    def test_equal_special_values_are_unchanged(self) -> None:
        for value in ("nan", "[nan]", "inf", "1979-05-27T07:00:00+01:00", "07:32:00"):
            with self.subTest(value=value):
                self.assertEqual(_diff(f"v = {value}", f"v = {value}"), TomlKeyDiff())

    def test_scalar_replaced_by_table_is_removed_and_added(self) -> None:
        self.assertEqual(
            _diff("a = 1", "[a]\nb = 1"),
            TomlKeyDiff(added=("a.b",), removed=("a",)),
        )

    def test_filled_empty_table_is_removed_and_added(self) -> None:
        self.assertEqual(
            _diff("[a]", "[a]\nb = 1"),
            TomlKeyDiff(added=("a.b",), removed=("a",)),
        )

    def test_inputs_are_not_mutated(self) -> None:
        before = {"t": {"a": [1]}}
        after = {"t": {"a": [2]}}
        diff_toml_flat_keys(before, after)
        self.assertEqual((before, after), ({"t": {"a": [1]}}, {"t": {"a": [2]}}))

    def test_rejects_non_mappings_and_non_string_keys(self) -> None:
        for bad in (None, [], "a = 1", {1: 2}, {"t": {1: 2}}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    diff_toml_flat_keys(bad, {})
                with self.assertRaises(TypeError):
                    diff_toml_flat_keys({}, bad)


if __name__ == "__main__":
    unittest.main()
