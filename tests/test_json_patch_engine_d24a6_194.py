import copy
import unittest

from repo_ready.json_patch_engine_d24a6_194 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_escapes_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_array_insert_and_append(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [None, 2]})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
            {"op": "move", "from": "/c", "path": "/c"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op_passes_and_distinguishes_bool_from_number(self) -> None:
        doc = {"a": [1, {"b": True}], "s": "x"}
        ok = [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]
        self.assertEqual(apply_patch(doc, ok), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 1}])

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": 1}
        patch = [
            {"op": "move", "from": "/a~1b", "path": "/m~0n"},
            {"op": "test", "path": "/m~0n", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), {"m~n": 1})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_input_document_and_patch_values_not_shared(self) -> None:
        doc = {"a": [1]}
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        result["a"].append(2)
        result["b"]["v"].append(2)
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(value, {"v": [1]})

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        bad = [
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "remove", "path": "/a/-"},
        ]
        for operation in bad:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [operation])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1, "o": {}}
        bad = [
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "remove", "path": "/o/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "remove", "path": ""},
        ]
        for operation in bad:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [operation])

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        for target in ("/a/b/c", "/a/x"):
            with self.subTest(target=target):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "move", "from": "/a", "path": target}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        bad = [
            "add",
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
        ]
        for operation in bad:
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
