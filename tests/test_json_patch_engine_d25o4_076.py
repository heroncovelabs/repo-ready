import copy
import unittest

from repo_ready.json_patch_engine_d25o4_076 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(resolve_pointer({"": 1}, "/"), 1)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        document = {"a/b": [{"m~n": 5}]}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/m~0n"), 5)

    def test_rejects_leading_zero_and_out_of_range_index(self) -> None:
        for pointer in ("/a/01", "/a/2", "/a/-", "/a/-1", "/a/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer({"a": [1, 2]}, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        result = apply_patch(
            {"a": [1, 3]},
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_at_root_replaces_document(self) -> None:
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
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        result["c"]["b"].append(2)
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_and_distinguishes_booleans(self) -> None:
        document = {"a": [1, {"b": True}]}
        self.assertEqual(apply_patch(document, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}]), document)
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "test", "path": "/a/1/b", "value": 1}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "add", "path": "/m~0n", "value": 2},
                {"op": "move", "from": "/a~1b", "path": "/c~1d"},
            ],
        )
        self.assertEqual(result, {"m~n": 2, "c/d": 1})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_does_not_mutate_input(self) -> None:
        document = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(document)
        apply_patch(document, [{"op": "replace", "path": "/a/1/b", "value": 3}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(document, snapshot)

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "b": [1]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/c", "value": 3},
            {"op": "remove", "path": "/a"},
            {"op": "add", "path": "/b/-", "value": 2},
            {"op": "test", "path": "/c", "value": 4},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_rejects_move_into_own_descendant(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_rejects_missing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_rejects_invalid_array_indices(self) -> None:
        patches = [
            [{"op": "add", "path": "/a/3", "value": 1}],
            [{"op": "add", "path": "/a/01", "value": 1}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "replace", "path": "/a/2", "value": 1}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": [1, 2]}, patch)

    def test_rejects_missing_targets(self) -> None:
        patches = [
            [{"op": "remove", "path": "/x"}],
            [{"op": "replace", "path": "/x", "value": 1}],
            [{"op": "move", "from": "/x", "path": "/y"}],
            [{"op": "copy", "from": "/x", "path": "/y"}],
            [{"op": "test", "path": "/x", "value": 1}],
            [{"op": "remove", "path": ""}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)

    def test_rejects_malformed_operations(self) -> None:
        patches = [
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": 1, "value": 1}],
            ["not an object"],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)

    def test_rejects_non_sequence_patch(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "test", "path": "", "value": {}})


if __name__ == "__main__":
    unittest.main()
