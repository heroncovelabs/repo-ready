import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_113 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
            {"op": "add", "path": "/b", "value": {"c": None}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": None}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "old"}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": "new"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": "new"})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
            {"op": "move", "from": "/a", "path": "/a"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "y": 1, "list": [2, 3, 1]})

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

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": True}], "f": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/f", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_uses_json_equality(self) -> None:
        for value, expected in ((1, True), (0, False), ("1", 1), ([1], {"0": 1})):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch({"v": value}, [{"op": "test", "path": "/v", "value": expected}])

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "move", "from": "/a~1b", "path": "/c~0d"},
            {"op": "remove", "path": "/m~0n"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"c~d": 1})

    def test_input_and_values_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/v", "value": value},
                {"op": "add", "path": "/v/nested/-", "value": 2},
                {"op": "remove", "path": "/a/0"},
                {"op": "replace", "path": "/b/c", "value": 2},
            ],
        )
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"nested": [1]})
        self.assertEqual(result, {"a": [2], "b": {"c": 2}, "v": {"nested": [1, 2]}})


class RollbackTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_rolls_back(self) -> None:
        doc = {"a": [1, 2]}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": [1, 2]})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_missing_parents(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/a/b", "path": "/x/y"},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "test", "path": "/x/y", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}, "ab": 1}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a"})
        # A shared string prefix is not a pointer prefix.
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": {"b": {}}}
        )

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "/b"},
            {"op": "move", "path": "/b"},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
            "not an object",
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
