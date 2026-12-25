import copy
import unittest

from repo_ready.json_patch_engine_d25o2_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_is_empty_token_list(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_invalid_escapes_and_missing_slash(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": [10, 20]}]}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x/1"), 20)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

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

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_passes_on_equal_values(self) -> None:
        doc = {"a": {"b": [1, "x", None]}, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": {"b": [1, "x", None]}},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~1~0"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "/~": 2})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_nested_input_untouched(self) -> None:
        doc = {"nested": {"x": [1]}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/nested/x/-", "value": 2},
                    {"op": "remove", "path": "/nested/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "test", "path": "/a/9", "value": 0},
        ):
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_missing_parents_and_members(self) -> None:
        doc = {"a": {"b": 1}}
        for op in (
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/a/b/c", "value": 1},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "move", "from": "/missing", "path": "/c"},
            {"op": "copy", "from": "/missing", "path": "/c"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
            {"op": "move", "from": "/missing", "path": "/missing"},
        ):
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "copy", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not-an-object"],
        ):
            with self.subTest(patch=patch):
                self.assert_fails({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
