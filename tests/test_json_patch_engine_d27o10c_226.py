import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_226 import (
    JsonPatchError,
    PatchTestFailed,
    PointerError,
    apply_patch,
    escape_token,
    get_value,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_and_tilde_zero(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        # ~01 must become "~1" (not "/"): ~0 is decoded as a single step.
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_roundtrip(self):
        for raw in ["a/b", "m~n", "~1/~0", "plain"]:
            self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("bad~2")
        with self.assertRaises(PointerError):
            unescape_token("trailing~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("foo")

    def test_pointer_must_be_string(self):
        with self.assertRaises(PointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_traversal_over_dicts_and_lists(self):
        doc = {"a": [{"b": 1}, {"c~d/e": 2}]}
        self.assertEqual(get_value(doc, "/a/0/b"), 1)
        self.assertEqual(get_value(doc, "/a/1/c~0d~1e"), 2)
        self.assertIs(get_value(doc, ""), doc)

    def test_get_value_missing_key_raises(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/b")

    def test_get_value_scalar_traversal_raises(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/a/b")

    def test_apply_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a/1/b", "value": 99},
            {"op": "add", "path": "/a/-", "value": 3},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, {"b": 99}, 3]})


class TestOperations(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_list_insert_middle(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])

    def test_add_list_append_with_dash(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zz"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]),
                         [7, 2])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}},
                        [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]),
            [2, 3, 1],
        )

    def test_move_prefix_into_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(PointerError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_same_location_is_allowed(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

    def test_copy_object_member_is_independent(self):
        result = apply_patch({"a": {"x": [1]}},
                             [{"op": "copy", "from": "/a", "path": "/b"},
                              {"op": "add", "path": "/b/x/-", "value": 2}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_op_success_allows_following_ops(self):
        result = apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1},
                                        {"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_test_op_structural_equality(self):
        apply_patch({"a": [1, {"b": "c"}]},
                    [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}])

    def test_test_op_distinguishes_bool_from_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_rolls_back_earlier_ops(self):
        doc = {"a": 1}
        with self.assertRaises(PointerError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2},
                              {"op": "replace", "path": "/missing", "value": 3}])
        self.assertEqual(doc, {"a": 1})

    def test_result_not_aliased_to_input_value(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/x", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])

    def test_dash_invalid_for_replace_and_remove(self):
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_missing_parent_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unsupported_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a"}])

    def test_missing_op_path_value_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a"}])

    def test_patch_must_be_list_of_objects(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_invalid_escape_in_patch_path_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])


if __name__ == "__main__":
    unittest.main()
