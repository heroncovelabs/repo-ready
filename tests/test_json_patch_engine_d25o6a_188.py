import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_188 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_resolves_escaped_keys_and_list_indices(self) -> None:
        doc = {"a/b": {"m~n": [10, 20]}, "": 5}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n/1"), 20)
        self.assertEqual(resolve_pointer(doc, "/"), 5)

    def test_rejects_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_leading_zero_and_non_numeric_indices(self) -> None:
        for pointer in ("/01", "/-1", "/x", "/-"):
            with self.assertRaises(JsonPatchError):
                resolve_pointer([1, 2], pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPatchError):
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

    def test_add_replaces_whole_document_at_root(self) -> None:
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
                {"op": "replace", "path": "/a", "value": {"x": 1}},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [1, 9]})

    def test_replace_root(self) -> None:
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
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": 1},
        )

    def test_copy_is_independent_of_source(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": {"b": [1, "x"]}, "k~/": True}
        patch = [
            {"op": "test", "path": "/a", "value": {"b": [1, "x"]}},
            {"op": "test", "path": "/k~0~1", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": {"b": [1, 2]}})

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestErrors(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_add_index_past_end(self) -> None:
        self.assertPatchFails([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_remove_index_out_of_range_and_dash(self) -> None:
        self.assertPatchFails([1], [{"op": "remove", "path": "/1"}])
        self.assertPatchFails([1], [{"op": "remove", "path": "/-"}])

    def test_add_with_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/missing/b", "value": 1}])

    def test_add_under_scalar_parent(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_member_and_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_missing_target(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_or_copy_from_missing_source(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "/x", "path": "/y"}])
        self.assertPatchFails({"a": 1}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "bogus", "path": "/a"}])
        self.assertPatchFails({}, [{"path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, ["not-an-object"])
        self.assertPatchFails({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
