import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from repo_ready.json_patch_engine_d26o7b_049 import (  # noqa: E402
    JsonPatchError,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde1_and_tilde0(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_tilde0_before_tilde1_order(self):
        # "~01" must decode to "~1", not "/"
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")

    def test_missing_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a": [{"b": 1}, {"c": [2, 3]}]}
        self.assertEqual(resolve_pointer(doc, "/a/1/c/0"), 2)

    def test_resolve_does_not_accept_leading_zero_index(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_missing_key(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_through_scalar(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class InputImmutabilityTests(unittest.TestCase):
    def test_input_document_and_patch_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        patch = [{"op": "add", "path": "/a/-", "value": {"new": [1]}},
                 {"op": "replace", "path": "/a/1/b", "value": 9}]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result, {"a": [1, {"b": 9}, {"new": [1]}]})

    def test_added_value_is_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_add_array_insert_middle(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]),
                         {"a": [1, 2, 3]})

    def test_add_array_append_with_dash(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]),
                         {"a": [1, 2]})

    def test_add_array_at_length_index(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]),
                         {"a": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_index_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 2}])

    def test_add_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 2}])

    def test_add_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/x", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]),
                         {"a": [1, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_remove_dash_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]),
                         {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}]),
                         {"a": [9, 2]})

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_replace_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/1", "value": 2}])


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(apply_patch({"a": {"x": 1}, "b": {}},
                                     [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
                         {"a": {}, "b": {"y": 1}})

    def test_move_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]},
                                     [{"op": "move", "from": "/a/0", "path": "/a/-"}]),
                         {"a": [2, 3, 1]})

    def test_move_onto_self_is_noop(self):
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
                         {"ab": 1})

    def test_move_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_move_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class CopyTests(unittest.TestCase):
    def test_copy_member_is_deep(self):
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_array_element(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a/0", "path": "/a/-"}]),
                         {"a": [1, 1]})

    def test_copy_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes(self):
        self.assertEqual(apply_patch({"a": [1, {"b": "x"}]},
                                     [{"op": "test", "path": "/a/1/b", "value": "x"}]),
                         {"a": [1, {"b": "x"}]})

    def test_test_fails_on_value_mismatch(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_nested_bool_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_json_equal_number_types(self):
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "remove", "path": "/list/0"},
        ]
        before = copy.deepcopy(doc)
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_in_middle_leaves_no_partial_result(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/c", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_successful_retry_after_failure_is_clean(self):
        doc = {"a": 1}
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2},
                              {"op": "test", "path": "/a", "value": 3}])
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}]),
                         {"a": 2})


class PatchValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_invalid_pointer_in_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])

    def test_invalid_escape_in_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~3"}])

    def test_move_missing_from_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


class EscapingIntegrationTests(unittest.TestCase):
    def test_keys_with_slash_and_tilde(self):
        doc = {"a/b": 1, "c~d": 2}
        result = apply_patch(doc, [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/c~0d", "value": 3},
        ])
        self.assertEqual(result, {"a/b": 1, "c~d": 3})


if __name__ == "__main__":
    unittest.main()
