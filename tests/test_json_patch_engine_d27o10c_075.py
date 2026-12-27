import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_075 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/n/x"):
            with self.assertRaises(JsonPatchError, msg=pointer):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": "x"},
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/foo/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4, 5], "bar": "x"})

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "z"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "z", "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/2"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(doc, [{"op": "add", "path": "/b/d", "value": value}])
        result["b"]["d"]["nested"].append(1)
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"nested": []})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "remove", "path": "/a/b"},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}])
        for path in ("/list/2", "/list/-"):
            self.assert_fails(doc, [{"op": "remove", "path": path}])
            self.assert_fails(doc, [{"op": "replace", "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_targets(self) -> None:
        self.assert_fails({}, [{"op": "remove", "path": "/a"}])
        self.assert_fails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assert_fails({}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assert_fails({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a"}])
        self.assert_fails({}, [{"op": "bogus", "path": "/a"}])
        self.assert_fails({}, [{"path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "copy", "path": "/a"}])
        self.assert_fails({}, ["not an object"])
        self.assert_fails({}, {"op": "add", "path": "/a", "value": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
