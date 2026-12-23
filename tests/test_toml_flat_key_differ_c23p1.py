import datetime
import tomllib
import unittest
from types import MappingProxyType

from repo_ready.toml_flat_key_differ_c23p1 import (
    TomlKeyDiff,
    diff_toml_keys,
    flatten_toml,
    quote_key,
)


class TestQuoteKey(unittest.TestCase):
    def test_bare_keys_unchanged(self) -> None:
        self.assertEqual(quote_key("name"), "name")
        self.assertEqual(quote_key("ini_options-2"), "ini_options-2")

    def test_non_bare_keys_quoted(self) -> None:
        self.assertEqual(quote_key("a.b"), '"a.b"')
        self.assertEqual(quote_key("with space"), '"with space"')
        self.assertEqual(quote_key(""), '""')
        self.assertEqual(quote_key("café"), '"café"')

    def test_escapes(self) -> None:
        self.assertEqual(quote_key('say "hi"'), '"say \\"hi\\""')
        self.assertEqual(quote_key("back\\slash"), '"back\\\\slash"')
        self.assertEqual(quote_key("tab\there\n"), '"tab\\there\\n"')
        self.assertEqual(quote_key("\x00\x7f"), '"\\u0000\\u007F"')

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            quote_key(1)  # type: ignore[arg-type]


class TestFlattenToml(unittest.TestCase):
    def test_nested_tables_flattened(self) -> None:
        document = tomllib.loads(
            "title = 'x'\n[tool.pytest.ini_options]\naddopts = '-q'\n[tool.ruff]\nline-length = 100\n"
        )
        self.assertEqual(
            flatten_toml(document),
            {
                "title": "x",
                "tool.pytest.ini_options.addopts": "-q",
                "tool.ruff.line-length": 100,
            },
        )

    def test_arrays_and_array_of_tables_are_leaves(self) -> None:
        document = tomllib.loads("deps = ['a', 'b']\n[[servers]]\nname = 'one'\n")
        self.assertEqual(
            flatten_toml(document),
            {"deps": ["a", "b"], "servers": [{"name": "one"}]},
        )

    def test_empty_table_is_leaf(self) -> None:
        self.assertEqual(flatten_toml({"a": {}, "b": {"c": {}}}), {"a": {}, "b.c": {}})

    def test_empty_document(self) -> None:
        self.assertEqual(flatten_toml({}), {})

    def test_dotted_key_does_not_collide_with_nesting(self) -> None:
        flat = flatten_toml({"a.b": 1, "a": {"b": 2}})
        self.assertEqual(flat, {'"a.b"': 1, "a.b": 2})

    def test_accepts_any_mapping(self) -> None:
        self.assertEqual(flatten_toml(MappingProxyType({"a": MappingProxyType({"b": 1})})), {"a.b": 1})

    def test_all_toml_scalar_types_accepted(self) -> None:
        document = {
            "s": "x",
            "i": 1,
            "f": 1.5,
            "b": True,
            "dt": datetime.datetime(2024, 1, 2, 3, 4, 5),
            "d": datetime.date(2024, 1, 2),
            "t": datetime.time(3, 4, 5),
        }
        self.assertEqual(flatten_toml(document), document)

    def test_non_mapping_document_rejected(self) -> None:
        for bad in (None, [], "a = 1", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                flatten_toml(bad)  # type: ignore[arg-type]

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            flatten_toml({"a": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_values_rejected(self) -> None:
        for bad in (None, {1, 2}, (1, 2), b"x", object()):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "at a.b"):
                flatten_toml({"a": {"b": bad}})

    def test_unsupported_value_inside_array_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "NoneType"):
            flatten_toml({"a": [1, [None]]})
        with self.assertRaises(TypeError):
            flatten_toml({"a": [{"b": None}]})

    def test_self_referencing_table_rejected(self) -> None:
        table: dict[str, object] = {}
        table["self"] = table
        with self.assertRaises(ValueError):
            flatten_toml({"root": table})

    def test_self_referencing_array_rejected(self) -> None:
        array: list[object] = [1]
        array.append(array)
        with self.assertRaises(ValueError):
            flatten_toml({"a": array})

    def test_shared_subtable_is_not_a_cycle(self) -> None:
        shared = {"x": 1}
        self.assertEqual(flatten_toml({"a": shared, "b": shared}), {"a.x": 1, "b.x": 1})


class TestDiffTomlKeys(unittest.TestCase):
    def test_identical_documents(self) -> None:
        document = tomllib.loads("[a]\nb = 1\nc = [1, 2]\n")
        diff = diff_toml_keys(document, tomllib.loads("[a]\nb = 1\nc = [1, 2]\n"))
        self.assertEqual(diff, TomlKeyDiff((), (), ()))
        self.assertTrue(diff.is_empty)

    def test_added_removed_changed(self) -> None:
        before = tomllib.loads(
            "[project]\nname = 'demo'\nversion = '1.0'\n[tool.black]\nline-length = 88\n"
        )
        after = tomllib.loads(
            "[project]\nname = 'demo'\nversion = '1.1'\n[tool.ruff]\nline-length = 100\n"
            "[tool.ruff.lint]\nselect = ['E']\n"
        )
        diff = diff_toml_keys(before, after)
        self.assertEqual(diff.added, ("tool.ruff.line-length", "tool.ruff.lint.select"))
        self.assertEqual(diff.removed, ("tool.black.line-length",))
        self.assertEqual(diff.changed, ("project.version",))
        self.assertFalse(diff.is_empty)

    def test_output_sorted_regardless_of_insertion_order(self) -> None:
        after = {"z": 1, "m": 1, "a": {"y": 1, "b": 1}}
        diff = diff_toml_keys({}, after)
        self.assertEqual(diff.added, ("a.b", "a.y", "m", "z"))
        self.assertEqual(diff_toml_keys(after, {}).removed, ("a.b", "a.y", "m", "z"))

    def test_type_changes_are_changes(self) -> None:
        before = {"a": 1, "b": 1, "c": 0, "d": "1"}
        after = {"a": 1.0, "b": True, "c": False, "d": 1}
        self.assertEqual(diff_toml_keys(before, after).changed, ("a", "b", "c", "d"))

    def test_type_changes_inside_arrays(self) -> None:
        self.assertEqual(diff_toml_keys({"a": [1]}, {"a": [True]}).changed, ("a",))
        self.assertEqual(diff_toml_keys({"a": [{"x": 1}]}, {"a": [{"x": 1.0}]}).changed, ("a",))

    def test_nan_equals_nan(self) -> None:
        before = tomllib.loads("a = nan\nb = [nan]\n")
        after = tomllib.loads("a = nan\nb = [nan]\n")
        self.assertTrue(diff_toml_keys(before, after).is_empty)

    def test_array_order_and_length_matter(self) -> None:
        self.assertEqual(diff_toml_keys({"a": [1, 2]}, {"a": [2, 1]}).changed, ("a",))
        self.assertEqual(diff_toml_keys({"a": [1]}, {"a": [1, 1]}).changed, ("a",))

    def test_array_of_tables_change(self) -> None:
        before = tomllib.loads("[[bin]]\nname = 'a'\n")
        after = tomllib.loads("[[bin]]\nname = 'a'\n[[bin]]\nname = 'b'\n")
        self.assertEqual(diff_toml_keys(before, after), TomlKeyDiff((), (), ("bin",)))

    def test_table_replaced_by_scalar(self) -> None:
        diff = diff_toml_keys({"a": {"b": 1, "c": 2}}, {"a": 3})
        self.assertEqual(diff, TomlKeyDiff(("a",), ("a.b", "a.c"), ()))

    def test_empty_table_added_and_filled(self) -> None:
        self.assertEqual(diff_toml_keys({}, {"a": {}}), TomlKeyDiff(("a",), (), ()))
        self.assertEqual(diff_toml_keys({"a": {}}, {"a": {"b": 1}}), TomlKeyDiff(("a.b",), ("a",), ()))

    def test_quoted_keys_in_diff(self) -> None:
        before = tomllib.loads('[tool]\n"a.b" = 1\n')
        after = tomllib.loads("[tool.a]\nb = 1\n")
        self.assertEqual(diff_toml_keys(before, after), TomlKeyDiff(("tool.a.b",), ('tool."a.b"',), ()))

    def test_datetime_change(self) -> None:
        before = tomllib.loads("when = 2024-01-01T00:00:00Z\n")
        after = tomllib.loads("when = 2024-01-01T00:00:01Z\n")
        self.assertEqual(diff_toml_keys(before, after).changed, ("when",))

    def test_inputs_not_mutated(self) -> None:
        before = {"a": {"b": [1, 2]}}
        after = {"a": {"b": [1, 3]}}
        diff_toml_keys(before, after)
        self.assertEqual(before, {"a": {"b": [1, 2]}})
        self.assertEqual(after, {"a": {"b": [1, 3]}})

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            diff_toml_keys(None, {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_toml_keys({}, [("a", 1)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_toml_keys({"a": None}, {})

    def test_result_is_frozen(self) -> None:
        diff = diff_toml_keys({}, {"a": 1})
        with self.assertRaises(AttributeError):
            diff.added = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
