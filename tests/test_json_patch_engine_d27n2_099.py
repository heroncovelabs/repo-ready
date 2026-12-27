import copy
import unittest

from repo_ready.json_patch_engine_d27n2_099 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTests(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
            {"op": "add", "path": "/b~1c", "value": {"x": 1}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b/c": {"x": 1}})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "replace", "path": "/a/0", "value": "x"},
            {"op": "replace", "path": "/b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": ["x", 2], "b": None})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
            {"op": "move", "from": "/c", "path": "/c"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "list": [2, 3, 1], "c": 1})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": 2}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/t", 1), ("/a/0", True), ("/a/0", "1"), ("/a", [1])):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_input_and_values_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"v": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/x", "value": value},
                {"op": "add", "path": "/x/v/-", "value": 2},
                {"op": "remove", "path": "/a/0"},
                {"op": "replace", "path": "/b/c", "value": 2},
            ],
        )
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"v": [1]})
        self.assertEqual(result, {"a": [2], "b": {"c": 2}, "x": {"v": [1, 2]}})


class AtomicityAndErrorTests(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_any_failure(self) -> None:
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/0", "value": 5},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        bad = [
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "test", "path": "/a/-", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "s": 1}
        bad = [
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/y", "value": 0},
            {"op": "remove", "path": "/a/b/c"},
            {"op": "replace", "path": "/a/b", "value": 0},
            {"op": "move", "from": "/s", "path": "/x/y"},
            {"op": "copy", "from": "/s", "path": "/x/y"},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        for from_path, path in (("/a", "/a/b"), ("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(path=path), self.assertRaisesRegex(JsonPatchError, "descendant"):
                apply_patch(doc, [{"op": "move", "from": from_path, "path": path}])
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": {"b": {}}})

    def test_malformed_operations(self) -> None:
        bad = [
            "not a dict",
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": 3, "value": 1},
            {"op": "remove", "path": ""},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
