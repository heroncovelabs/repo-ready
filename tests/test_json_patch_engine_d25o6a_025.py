import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_valid(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~", "/a~2", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": 2}], "": 3}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x"), 2)
        self.assertEqual(resolve_pointer(doc, "/"), 3)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/2", "/a/-", "/a/01", "/a/-1", "/a/x", "/b", "/a/0/c"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class ApplyPatchTestCase(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_at_array_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": None})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "c": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/d"},
            {"op": "move", "from": "/c/0", "path": "/c/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 3},
            {"op": "move", "from": "/m~0n", "path": "/~1"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 3, "/": 2})

    def test_input_document_and_patch_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"x": [1]}
        patch = [
            {"op": "add", "path": "/v", "value": value},
            {"op": "remove", "path": "/a/0"},
            {"op": "move", "from": "/b/c", "path": "/d"},
        ]
        snapshot_doc, snapshot_patch = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["v"]["x"].append(2)
        self.assertEqual(doc, snapshot_doc)
        self.assertEqual(patch, snapshot_patch)

    def test_failed_test_rolls_back_all_changes(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2 failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_any_failure_rolls_back(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a/b", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaisesRegex(JsonPatchError, "descendant"):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_allowed(self) -> None:
        doc = {"a": 1, "ab": {}}
        result = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_invalid_array_indices_rejected(self) -> None:
        cases = [
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "remove", "path": "/a/-"},
            {"op": "remove", "path": "/a/2"},
            {"op": "replace", "path": "/a/x", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": [1, 2]}, [operation])

    def test_missing_parent_rejected(self) -> None:
        cases = [
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/a/b", "value": 1},
            {"op": "copy", "from": "/a", "path": "/x/y"},
            {"op": "move", "from": "/a", "path": "/x/y"},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])

    def test_missing_targets_rejected(self) -> None:
        cases = [
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "test", "path": "/x", "value": 1},
            {"op": "remove", "path": ""},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])

    def test_malformed_operations_rejected(self) -> None:
        cases = [
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "move", "path": "/b"},
            {"op": "add", "path": "b", "value": 1},
            "not an object",
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
