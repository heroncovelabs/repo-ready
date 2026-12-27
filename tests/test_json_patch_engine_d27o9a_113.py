import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_113 import (
    JSONPatchError,
    apply_patch,
    parse_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_order_tilde_one_then_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("/a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer(None)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/3", "value": 2}])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zz"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 7}]), {"l": [7, 2]})

    def test_replace_missing_target_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class TestMoveOperation(unittest.TestCase):
    def test_move_member(self):
        self.assertEqual(
            apply_patch({"a": {"v": 1}, "b": {}}, [{"op": "move", "from": "/a/v", "path": "/b/v"}]),
            {"a": {}, "b": {"v": 1}},
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/nope", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_onto_itself_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_sibling_with_shared_prefix_string_allowed(self):
        # "/ab" is not a descendant of "/a" even though the strings share a prefix.
        self.assertEqual(
            apply_patch({"a": 1, "x": {}}, [{"op": "move", "from": "/a", "path": "/x/ab"}]),
            {"x": {"ab": 1}},
        )


class TestCopyOperation(unittest.TestCase):
    def test_copy_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTestOperation(unittest.TestCase):
    def test_test_passes(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1})

    def test_test_fails_on_value_mismatch(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_fails_on_missing_path(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_distinguishes_bool_from_int_in_nested_value(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [True]}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_in_later_op_leaves_input_unchanged(self):
        doc = {"a": {"x": 1}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a/x", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_successful_patch_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        original = copy.deepcopy(doc)
        patch = [{"op": "replace", "path": "/a/1/b", "value": 3}]
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, {"b": 3}]})
        self.assertEqual(doc, original)
        self.assertEqual(patch, [{"op": "replace", "path": "/a/1/b", "value": 3}])


class TestEscapingInPatches(unittest.TestCase):
    def test_slash_in_key_via_tilde_one(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]), {"a/b": 1})

    def test_tilde_in_key_via_tilde_zero(self):
        self.assertEqual(apply_patch({"m~n": 1}, [{"op": "replace", "path": "/m~0n", "value": 2}]), {"m~n": 2})

    def test_invalid_escape_in_patch_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a~3", "value": 1}])


class TestEdgeErrors(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/x"}])

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/2"}])

    def test_dash_not_valid_for_remove(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_missing_parent_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_traversing_scalar_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
