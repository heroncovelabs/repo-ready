import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_026 import (
    JSONPatchError,
    apply_patch,
    escape_token,
    get_value,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_literal(self):
        # "~01" must decode to "~1", not "/"
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_roundtrip(self):
        raw = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JSONPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JSONPatchError):
            unescape_token("abc~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("a/b")

    def test_get_value_traverses_dicts_and_lists(self):
        doc = {"a/b": [{"x~y": 7}]}
        self.assertEqual(get_value(doc, "/a~1b/0/x~0y"), 7)

    def test_get_value_missing_raises(self):
        with self.assertRaises(JSONPatchError):
            get_value({"a": 1}, "/b")

    def test_apply_does_not_mutate_input(self):
        doc = {"a": {"b": [1, 2]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": 3}]
        snapshot = copy.deepcopy(doc)
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": {"b": [1, 2, 3]}})
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)

    def test_returned_value_does_not_alias_input(self):
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class AddOpTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_list_insert_at_index(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_list_append_with_dash(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_list_at_length_allowed(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])


class RemoveOpTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceOpTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveOpTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_prefix_into_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_sibling_with_shared_string_prefix_allowed(self):
        # "/a" is not a prefix of "/ab" as a path segment
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1}
        )

    def test_move_missing_source_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


class CopyOpTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": 1}, "b": {"x": 1}},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_matching_value_passes(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_mismatch_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is now 99
        ]
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"list": [1, 2]}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [
                {"op": "remove", "path": "/list/0"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"list": [1, 2]})

    def test_failed_patch_raises_not_partial(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [
                {"op": "add", "path": "/x", "value": 1},
                {"op": "bogus", "path": "/y"},
            ])


class EdgeErrorTests(unittest.TestCase):
    def test_unknown_op_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_key_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_operation_not_object_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, ["add"])

    def test_patch_not_list_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, {"op": "add"})

    def test_path_not_string_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_list_index_out_of_bounds_add(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_list_index_out_of_bounds_replace(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_list_index_out_of_bounds_remove(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-1", "value": 2}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 2}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 2}])

    def test_dash_invalid_for_replace_and_remove(self):
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 2}])
        with self.assertRaises(JSONPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_missing_parent_add_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_for_list_index_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": {}}, [{"op": "add", "path": "/a/0/x", "value": 1}])

    def test_traverse_into_scalar_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_move_root_as_source_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])


if __name__ == "__main__":
    unittest.main()
