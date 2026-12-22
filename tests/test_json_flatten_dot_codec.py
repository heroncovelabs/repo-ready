import json
import unittest

from repo_ready.json_flatten_dot_codec import (
    KeyCollisionError,
    flatten,
    parse_path,
    unflatten,
)


class TestFlatten(unittest.TestCase):
    def test_nested_dicts_and_lists(self) -> None:
        doc = {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None}
        self.assertEqual(
            flatten(doc),
            {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None},
        )

    def test_output_follows_document_order(self) -> None:
        doc = {"z": 1, "a": {"y": 2, "b": 3}, "m": [4, 5]}
        self.assertEqual(list(flatten(doc)), ["z", "a.y", "a.b", "m.0", "m.1"])

    def test_scalar_leaf_types_are_preserved(self) -> None:
        doc = {"n": None, "t": True, "f": False, "i": -3, "x": 1.5, "s": ""}
        self.assertEqual(flatten(doc), doc)

    def test_empty_root(self) -> None:
        self.assertEqual(flatten({}), {})

    def test_empty_containers_are_leaves(self) -> None:
        self.assertEqual(
            flatten({"a": {}, "b": [], "c": [[], {}]}),
            {"a": {}, "b": [], "c.0": [], "c.1": {}},
        )

    def test_empty_container_leaves_are_fresh_copies(self) -> None:
        inner: list[int] = []
        flat = flatten({"a": inner})
        self.assertIsNot(flat["a"], inner)

    def test_separator_and_backslash_in_keys_are_escaped(self) -> None:
        self.assertEqual(
            flatten({"a.b": {"c\\d": 1}}),
            {"a\\.b.c\\\\d": 1},
        )

    def test_digit_keys_are_marked_as_object_members(self) -> None:
        self.assertEqual(
            flatten({"0": {"12": "x"}, "items": ["y"]}),
            {"\\0.\\12": "x", "items.0": "y"},
        )

    def test_empty_string_keys(self) -> None:
        self.assertEqual(flatten({"": {"": 1}}), {".": 1})
        self.assertEqual(flatten({"": 1}), {"": 1})

    def test_custom_separator(self) -> None:
        self.assertEqual(
            flatten({"a/b": {"c.d": [1]}}, sep="/"),
            {"a\\/b/c.d/0": 1},
        )

    def test_unicode_keys(self) -> None:
        self.assertEqual(flatten({"ключ": {"名": 1}}), {"ключ.名": 1})

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = json.dumps(doc)
        flatten(doc)
        self.assertEqual(json.dumps(doc), snapshot)

    def test_shared_subtrees_are_not_cycles(self) -> None:
        shared = {"x": 1}
        self.assertEqual(
            flatten({"a": shared, "b": [shared]}),
            {"a.x": 1, "b.0.x": 1},
        )

    def test_rejects_non_dict_root(self) -> None:
        for root in ([1, 2], "x", 3, None):
            with self.subTest(root=root):
                with self.assertRaises(TypeError):
                    flatten(root)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaisesRegex(TypeError, "keys must be str"):
            flatten({"a": {1: "x"}})  # type: ignore[dict-item]

    def test_rejects_unsupported_leaf_types(self) -> None:
        for leaf in ((1, 2), {1, 2}, b"x", object()):
            with self.subTest(leaf=leaf):
                with self.assertRaisesRegex(TypeError, "unsupported JSON value"):
                    flatten({"a": [leaf]})

    def test_rejects_non_finite_floats(self) -> None:
        for leaf in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(leaf=leaf):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    flatten({"a": leaf})

    def test_rejects_reference_cycles(self) -> None:
        doc: dict = {"a": []}
        doc["a"].append(doc)
        with self.assertRaisesRegex(ValueError, "cycle"):
            flatten(doc)

    def test_rejects_invalid_separators(self) -> None:
        for sep in ("", "..", "\\", "7"):
            with self.subTest(sep=sep):
                with self.assertRaises(ValueError):
                    flatten({"a": 1}, sep=sep)
        with self.assertRaises(TypeError):
            flatten({"a": 1}, sep=None)  # type: ignore[arg-type]


class TestParsePath(unittest.TestCase):
    def test_segments(self) -> None:
        self.assertEqual(parse_path("a.0.b"), ("a", 0, "b"))

    def test_escapes(self) -> None:
        self.assertEqual(parse_path("a\\.b.\\\\.\\0"), ("a.b", "\\", "0"))

    def test_escaped_ordinary_character(self) -> None:
        self.assertEqual(parse_path("\\ab"), ("ab",))

    def test_empty_segments(self) -> None:
        self.assertEqual(parse_path(""), ("",))
        self.assertEqual(parse_path("a..b"), ("a", "", "b"))

    def test_rejects_dangling_escape(self) -> None:
        with self.assertRaisesRegex(ValueError, "dangling escape"):
            parse_path("a\\")

    def test_rejects_leading_zero_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "leading zero"):
            parse_path("a.01")

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            parse_path(1)  # type: ignore[arg-type]


class TestUnflatten(unittest.TestCase):
    def test_rebuilds_nested_structure(self) -> None:
        flat = {"a.b": 1, "a.c.0": 10, "a.c.1.d": "x", "e": None}
        self.assertEqual(
            unflatten(flat),
            {"a": {"b": 1, "c": [10, {"d": "x"}]}, "e": None},
        )

    def test_list_order_follows_indices_not_key_order(self) -> None:
        self.assertEqual(unflatten({"a.1": "b", "a.0": "a"}), {"a": ["a", "b"]})

    def test_object_order_follows_first_seen_key(self) -> None:
        result = unflatten({"z.b": 1, "a": 2, "z.a": 3})
        self.assertEqual(list(result), ["z", "a"])
        self.assertEqual(list(result["z"]), ["b", "a"])

    def test_empty_mapping(self) -> None:
        self.assertEqual(unflatten({}), {})

    def test_empty_container_leaves(self) -> None:
        self.assertEqual(unflatten({"a": {}, "b.0": []}), {"a": {}, "b": [[]]})

    def test_rejects_non_dict_input(self) -> None:
        with self.assertRaises(TypeError):
            unflatten([("a", 1)])  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            unflatten({1: "x"})  # type: ignore[dict-item]

    def test_rejects_non_empty_container_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty container"):
            unflatten({"a": {"b": 1}})
        with self.assertRaisesRegex(ValueError, "non-empty container"):
            unflatten({"a": [1]})

    def test_rejects_invalid_leaf_values(self) -> None:
        with self.assertRaises(TypeError):
            unflatten({"a": (1,)})
        with self.assertRaises(ValueError):
            unflatten({"a": float("nan")})

    def test_rejects_index_at_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "root is an object"):
            unflatten({"0": 1})

    def test_rejects_sparse_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            unflatten({"a.0": 1, "a.2": 3})
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            unflatten({"a.1": 1})

    def test_rejects_malformed_paths(self) -> None:
        with self.assertRaises(ValueError):
            unflatten({"a\\": 1})
        with self.assertRaises(ValueError):
            unflatten({"a.00": 1})


class TestKeyCollisions(unittest.TestCase):
    def test_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(KeyCollisionError, ValueError))

    def test_leaf_then_descendant(self) -> None:
        with self.assertRaisesRegex(KeyCollisionError, "descends into a leaf"):
            unflatten({"a": 1, "a.b": 2})

    def test_descendant_then_leaf(self) -> None:
        with self.assertRaisesRegex(KeyCollisionError, "collides"):
            unflatten({"a.b": 2, "a": 1})

    def test_empty_container_leaf_with_descendant(self) -> None:
        with self.assertRaises(KeyCollisionError):
            unflatten({"a": {}, "a.b": 1})
        with self.assertRaises(KeyCollisionError):
            unflatten({"a.0": 1, "a": []})

    def test_list_versus_object(self) -> None:
        with self.assertRaisesRegex(KeyCollisionError, "expected list index"):
            unflatten({"a.0": 1, "a.b": 2})
        with self.assertRaisesRegex(KeyCollisionError, "expected object key"):
            unflatten({"a.b": 2, "a.0": 1})

    def test_digit_key_versus_index(self) -> None:
        with self.assertRaises(KeyCollisionError):
            unflatten({"a.0": 1, "a.\\0": 2})

    def test_different_spellings_of_same_path(self) -> None:
        with self.assertRaisesRegex(KeyCollisionError, "collides"):
            unflatten({"a.b": 1, "a.\\b": 2})


class TestRoundTrip(unittest.TestCase):
    DOCS = [
        {},
        {"a": 1},
        {"a": {"b": {"c": [1, 2, {"d": [None, True, 2.5]}]}}},
        {"": {"": [""]}, ".": {"..": "\\"}, "\\.": {"\\": 0}},
        {"0": {"1": [{"2": "x"}]}, "007": [[], {}], "-1": 1, "1.5": 2},
        {"matrix": [[1, 2], [3, [4, [5]]]], "empty": {"l": [], "d": {}}},
        {"x\\": {"\\y": [1]}, "a.b.c": "dots"},
        {"ключ": ["名", {"é": False}]},
    ]

    def test_round_trip_default_separator(self) -> None:
        for doc in self.DOCS:
            with self.subTest(doc=doc):
                self.assertEqual(unflatten(flatten(doc)), doc)

    def test_round_trip_custom_separators(self) -> None:
        for sep in ("/", ":", "|", " "):
            for doc in self.DOCS:
                with self.subTest(sep=sep, doc=doc):
                    self.assertEqual(unflatten(flatten(doc, sep=sep), sep=sep), doc)

    def test_round_trip_preserves_object_order(self) -> None:
        doc = {"z": {"y": 1, "b": 2}, "a": [3]}
        self.assertEqual(json.dumps(unflatten(flatten(doc))), json.dumps(doc))

    def test_flat_keys_round_trip(self) -> None:
        flat = {"a\\.b.\\0": 1, "c.0.\\\\": [], "": None}
        self.assertEqual(flatten(unflatten(flat)), flat)

    def test_flatten_is_deterministic(self) -> None:
        doc = {"b": [1, {"c": 2}], "a": {"0": 3}}
        first = flatten(doc)
        self.assertEqual(list(flatten(doc).items()), list(first.items()))


if __name__ == "__main__":
    unittest.main()
