import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_061 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_matters(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            unescape_token("a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("foo")

    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_pointer_tokens(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d/0"), ["a/b", "c~d", "0"])

    def test_empty_token_is_valid_key(self):
        self.assertEqual(parse_pointer("/"), [""])

    def test_traversal_into_dict_with_escaped_key(self):
        doc = {"a/b": {"c~d": 5}}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a~1b/c~0d", "value": 5}]), doc)

    def test_input_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        patch = [{"op": "add", "path": "/a/1/c", "value": [3]}]
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)
        self.assertEqual(result, {"a": [1, {"b": 2, "c": [3]}]})

    def test_result_does_not_share_value_with_patch(self):
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"] = 99
        self.assertEqual(value, {"x": 1})


class TestAdd(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_insert_middle(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_append_with_dash(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_at_length(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_null_value(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_index_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_missing_target_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class TestMoveCopy(unittest.TestCase):
    def test_move_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_into_own_descendant_fails(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_onto_same_path_is_noop(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_copy_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self):
        result = apply_patch(
            {"a": [1]},
            [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_json_equal_nested(self):
        self.assertTrue(json_equal({"a": [1.0, None]}, {"a": [1, None]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1], "b": 2}))


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_of_move_leaves_input_untouched(self):
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/y"}, {"op": "remove", "path": "/nope"}])
        self.assertEqual(doc, {"a": {"x": 1}})


class TestEdgeErrors(unittest.TestCase):
    def test_array_index_leading_zero_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_array_index_non_numeric_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_array_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_array_add_beyond_length_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_dash_not_valid_for_replace(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_missing_parent_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_traverse_into_scalar_rejected(self):
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_bad_pointer_in_patch_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])

    def test_operation_not_object_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_not_list_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
