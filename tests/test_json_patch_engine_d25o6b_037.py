import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_037 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/-1", "/n/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": True}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": True}})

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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/1", "value": 9}],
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

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])

    def test_escaped_paths(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/c~0d", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "c~d": 2})


class TestAtomicity(unittest.TestCase):
    def test_input_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_added_value_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assert_fails(doc, [{"op": "replace", "path": "/a/2", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/-"}])

    def test_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, [{"op": "add", "path": "/missing/child", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/child", "value": 1}])

    def test_missing_targets(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assert_fails({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "bogus", "path": "/a"}])
        self.assert_fails(doc, [{"path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "path": "/b"}])
        self.assert_fails(doc, ["not an object"])
        self.assert_fails(doc, [{"op": "add", "path": "b", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
