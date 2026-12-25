import copy
import unittest

from repo_ready.json_patch_engine_d25o5_125 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        doc = {"a/b": {"m~n": 7}, "": 3}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 3)

    def test_list_traversal(self) -> None:
        self.assertEqual(resolve_pointer({"a": [10, [20, 30]]}, "/a/1/0"), 20)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPointerError, msg=pointer):
                parse_pointer(pointer)

    def test_resolution_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.assertRaises(JsonPointerError, msg=pointer):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": None}})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_deep(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_uses_json_equality(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])
        apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": 1.0}])

    def test_escaped_paths(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})


class TestAtomicity(unittest.TestCase):
    def test_input_not_mutated(self) -> None:
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}])
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "b": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b/-", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/b", "value": []},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_added_value_not_aliased(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(1)
        self.assertEqual(value, {"x": []})


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/x", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/-", "value": 0}])

    def test_missing_parent(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}])
        self.assertPatchFails({"s": 1}, [{"op": "add", "path": "/s/t", "value": 1}])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "b", "value": 1}])
        self.assertPatchFails(doc, ["add"])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
