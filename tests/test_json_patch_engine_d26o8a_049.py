import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_049 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolves_escaped_keys_and_list_items(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/01", "/a/-", "/a/2", "/a/-1", "/a/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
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
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/1", "value": 7}],
        )
        self.assertEqual(result, {"a": 9, "b": [1, 7]})

    def test_replace_missing_target_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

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

    def test_move_into_own_descendant_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op_passes_and_distinguishes_bool_from_number(self) -> None:
        doc = {"a": [1, {"b": True}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 1}])

    def test_input_document_and_values_are_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        result["a"][-1]["nested"].append(1)
        self.assertEqual(doc, original)
        self.assertEqual(value, {"nested": []})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, original)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}],
            )
        self.assertEqual(doc, original)


class TestEdgeErrors(unittest.TestCase):
    def test_add_with_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_array_index_out_of_range_fails(self) -> None:
        for path in ("/list/3", "/list/01", "/list/-1"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"list": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_remove_with_end_marker_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"list": [1]}, [{"op": "remove", "path": "/list/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_add_under_scalar_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_from_missing_location_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/a"}])

    def test_malformed_operations_are_rejected(self) -> None:
        bad_patches = [
            {"op": "add", "path": "/a"},
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "value": 1}],
            [{"op": "move", "path": "/a"}],
            ["not an object"],
            [{"op": "add", "path": "a", "value": 1}],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
