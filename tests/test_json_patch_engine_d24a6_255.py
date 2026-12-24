import copy
import unittest

from repo_ready.json_patch_engine_d24a6_255 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_parse_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_parse_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        document = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertIs(resolve_pointer(document, ""), document)

    def test_resolve_rejects_bad_indices_and_missing_members(self) -> None:
        document = {"list": [1, 2], "n": 3}
        for pointer in ("/list/01", "/list/-", "/list/2", "/list/x", "/missing", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestApplyPatch(unittest.TestCase):
    def setUp(self) -> None:
        self.document = {"foo": "bar", "list": [1, 2, 3], "nested": {"a": {"b": 1}}}
        self.original = copy.deepcopy(self.document)

    def tearDown(self) -> None:
        self.assertEqual(self.document, self.original)

    def test_add(self) -> None:
        result = apply_patch(
            self.document,
            [
                {"op": "add", "path": "/baz", "value": {"q": 1}},
                {"op": "add", "path": "/list/0", "value": 0},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/5", "value": 5},
            ],
        )
        self.assertEqual(result["baz"], {"q": 1})
        self.assertEqual(result["list"], [0, 1, 2, 3, 4, 5])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch(self.document, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            self.document,
            [{"op": "remove", "path": "/foo"}, {"op": "remove", "path": "/list/1"}],
        )
        self.assertNotIn("foo", result)
        self.assertEqual(result["list"], [1, 3])

    def test_replace(self) -> None:
        result = apply_patch(
            self.document,
            [
                {"op": "replace", "path": "/foo", "value": "qux"},
                {"op": "replace", "path": "/list/2", "value": 30},
            ],
        )
        self.assertEqual(result["foo"], "qux")
        self.assertEqual(result["list"], [1, 2, 30])

    def test_move(self) -> None:
        result = apply_patch(
            self.document,
            [
                {"op": "move", "from": "/foo", "path": "/nested/foo"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/nested/a/b", "path": "/nested/a"},
            ],
        )
        self.assertEqual(result["nested"], {"a": 1, "foo": "bar"})
        self.assertEqual(result["list"], [2, 3, 1])
        self.assertNotIn("foo", result)

    def test_move_to_same_location_is_noop(self) -> None:
        result = apply_patch(self.document, [{"op": "move", "from": "/foo", "path": "/foo"}])
        self.assertEqual(result, self.original)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(self.document, [{"op": "copy", "from": "/nested", "path": "/dup"}])
        result["dup"]["a"]["b"] = 99
        self.assertEqual(result["nested"], {"a": {"b": 1}})

    def test_test_op(self) -> None:
        patch = [
            {"op": "test", "path": "/foo", "value": "bar"},
            {"op": "test", "path": "/nested", "value": {"a": {"b": 1}}},
        ]
        self.assertEqual(apply_patch(self.document, patch), self.original)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"x": 1}, [{"op": "test", "path": "/x", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "~/": 2})

    def test_failed_test_rolls_back_all_operations(self) -> None:
        patch = [
            {"op": "add", "path": "/new", "value": 1},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/nested/a/b", "value": 2},
            {"op": "test", "path": "/foo", "value": "nope"},
        ]
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(self.document, patch)

    def test_input_value_is_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch(self.document, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_rejects_moving_into_own_descendant(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(self.document, [{"op": "move", "from": "/nested", "path": "/nested/a/c"}])

    def test_rejects_invalid_array_indices(self) -> None:
        cases = [
            {"op": "add", "path": "/list/4", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/3"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/x", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(self.document, [operation])

    def test_rejects_missing_parents_and_targets(self) -> None:
        cases = [
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/foo/child", "value": 0},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/x"},
            {"op": "move", "from": "/missing", "path": "/x"},
            {"op": "test", "path": "/missing", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPointerError):
                apply_patch(self.document, [operation])

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "not an object",
            {"path": "/foo"},
            {"op": "frobnicate", "path": "/foo"},
            {"op": "add", "path": "/foo"},
            {"op": "move", "path": "/foo"},
            {"op": "remove", "path": ""},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(self.document, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch(self.document, {"op": "remove", "path": "/foo"})


if __name__ == "__main__":
    unittest.main()
