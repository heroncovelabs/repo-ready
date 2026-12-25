import copy
import unittest

from repo_ready.json_patch_engine_d25o1_169 import (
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

    def test_empty_token_is_a_valid_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": [10, 20]}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x/1"), 20)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_does_not_mutate_input(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1/b")
        self.assertEqual(doc, snapshot)

    def test_resolve_rejects_bad_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/2", "/a/-", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)

    def test_resolve_rejects_missing_member_and_scalar_traversal(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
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
        self.assertEqual(doc, {"list": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "z"}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": "z", "b": [0, 2]})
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
            {"a": {"b": [1]}},
            [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_success(self) -> None:
        doc = {"a/b": {"m~n": [1, {"x": None}]}}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a~1b/m~0n", "value": [1, {"x": None}]}]), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/c", "value": 2}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, snapshot)


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/list/-1", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/list/2"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/list/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/list/2", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_missing_target(self) -> None:
        self.assertPatchFails({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/a"}])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": {}}, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}])
        self.assertPatchFails({}, ["not an object"])
        self.assertPatchFails({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
