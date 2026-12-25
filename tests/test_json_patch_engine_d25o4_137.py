import copy
import unittest

from repo_ready.json_patch_engine_d25o4_137 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)

    def test_rejects_bad_traversal(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_member_insert_and_append(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/new", "value": {"x": 1}},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "new": {"x": 1}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "list": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/list/0"}],
        )
        self.assertEqual(result, {"list": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "list": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/list/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "list": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op_passes_and_distinguishes_types(self) -> None:
        doc = {"a": [1, {"b": True}], "n": 1}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 1}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "test", "path": "/m~0n", "value": 1},
            ],
        )
        self.assertEqual(result, {"m~n": 1})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        result["a"]["c"]["v"].append(2)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(value, {"v": [1]})

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        bad = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/2", "value": 0},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        bad = [
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "test", "path": "/missing", "value": 0},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        for source, target in (("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "move", "from": source, "path": target}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        bad = [
            "not-an-object",
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "copy", "path": "/b"},
            {"op": "add", "path": 3, "value": 1},
            {"op": "remove", "path": ""},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
