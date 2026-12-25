import copy
import unittest

from repo_ready.json_patch_engine_d25o5_088 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rfc6901_examples_resolve(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("foo", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for pointer in ("/list/01", "/list/-1", "/list/x", "/list/2", "/list/-"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_cannot_traverse_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "name": "x"})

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
                {"op": "replace", "path": "/a", "value": {"x": 1}},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_requires_existing_target(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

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
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op_passes_on_equal_values(self) -> None:
        doc = {"a/b": [1, {"c": None}], "m~n": "x"}
        patch = [
            {"op": "test", "path": "/a~1b", "value": [1, {"c": None}]},
            {"op": "test", "path": "/m~0n", "value": "x"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_whole_patch(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input_or_patch_values(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(value, {"nested": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_fails(self, doc, operation, error=JsonPatchError) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_add_with_missing_parent(self) -> None:
        self.assert_patch_fails({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)

    def test_add_with_invalid_array_index(self) -> None:
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assert_patch_fails(
                    {"list": [1, 2]}, {"op": "add", "path": path, "value": 0}, JsonPointerError
                )

    def test_remove_missing_member_or_index(self) -> None:
        self.assert_patch_fails({"a": 1}, {"op": "remove", "path": "/b"}, JsonPointerError)
        self.assert_patch_fails({"a": [1]}, {"op": "remove", "path": "/a/1"}, JsonPointerError)
        self.assert_patch_fails({"a": [1]}, {"op": "remove", "path": "/a/-"}, JsonPointerError)

    def test_remove_root_is_rejected(self) -> None:
        self.assert_patch_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_move_into_own_descendant_is_rejected(self) -> None:
        self.assert_patch_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_fails({"a": {}}, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_and_copy_from_missing_source(self) -> None:
        self.assert_patch_fails({}, {"op": "move", "from": "/x", "path": "/y"}, JsonPointerError)
        self.assert_patch_fails({}, {"op": "copy", "from": "/x", "path": "/y"}, JsonPointerError)

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a", "value": 1},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
        ):
            with self.subTest(operation=operation):
                self.assert_patch_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
