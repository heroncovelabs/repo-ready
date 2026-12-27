import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_013 import (
    PatchError,
    PointerError,
    apply_patch,
    escape_token,
    get_value,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_then_zero(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~")

    def test_escape_roundtrip(self):
        for tok in ["a/b", "m~n", "~1", "plain"]:
            self.assertEqual(unescape_token(escape_token(tok)), tok)

    def test_parse_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_parse_requires_leading_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("foo")

    def test_parse_requires_string(self):
        with self.assertRaises(PointerError):
            parse_pointer(None)

    def test_get_value_over_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(get_value(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(get_value(doc, "/a~1b/0"), 10)

    def test_index_leading_zero_rejected(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/01")

    def test_index_non_digit_rejected(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/-1")

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            get_value({"a": [1, 2]}, "/a/2")

    def test_traverse_scalar_rejected(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/a/b")

    def test_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            get_value({"a": 1}, "/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_add_array_inserts_at_index(self):
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]),
                         {"a": [1, 2, 3]})

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]),
                         {"a": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]),
                         {"a": [1, 3]})

    def test_remove_missing_key_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
                         {"a": "x"})

    def test_replace_missing_member_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 7}]),
                         {"a": [7, 2]})

    def test_move_object_member(self):
        self.assertEqual(apply_patch({"a": {"x": 1}, "b": 0},
                                     [{"op": "move", "from": "/a/x", "path": "/b"}]),
                         {"a": {}, "b": 1})

    def test_move_array_element(self):
        self.assertEqual(apply_patch({"a": [1, 2, 3]},
                                     [{"op": "move", "from": "/a/0", "path": "/a/-"}]),
                         {"a": [2, 3, 1]})

    def test_copy_member(self):
        self.assertEqual(apply_patch({"a": {"x": [1]}},
                                     [{"op": "copy", "from": "/a/x", "path": "/b"}]),
                         {"a": {"x": [1]}, "b": [1]})

    def test_copy_is_deep(self):
        doc = {"a": [1], "b": None}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"},
                                   {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_test_op_success_allows_following_ops(self):
        result = apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1},
                                        {"op": "replace", "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_test_op_mismatch_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_bool_is_not_number(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_op_missing_path_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_op_compares_nested_structures(self):
        apply_patch({"a": [{"k": 1}]}, [{"op": "test", "path": "/a", "value": [{"k": 1}]}])
        with self.assertRaises(PatchError):
            apply_patch({"a": [{"k": 1}]}, [{"op": "test", "path": "/a", "value": [{"k": 2}]}])


class TestNoMutation(unittest.TestCase):
    def test_input_document_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/1/c", "value": 3},
                          {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, snapshot)

    def test_patch_value_not_aliased_into_result(self):
        patch = [{"op": "add", "path": "/a", "value": {"x": 1}},
                 {"op": "add", "path": "/a/y", "value": 2}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch({}, patch)
        self.assertEqual(result, {"a": {"x": 1, "y": 2}})
        self.assertEqual(patch, snapshot)


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [{"op": "replace", "path": "/a", "value": 100},
                 {"op": "add", "path": "/list/-", "value": 3},
                 {"op": "test", "path": "/a", "value": 999}]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2},
                              {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, {"a": 1})


class TestEdgeErrors(unittest.TestCase):
    def test_add_array_index_out_of_range(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/5", "value": 1}])

    def test_add_array_index_leading_zero(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/01", "value": 1}])

    def test_add_array_index_negative_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-1", "value": 1}])

    def test_remove_array_index_out_of_range(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_missing_parent_add(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_replace(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_missing_parent_copy_destination(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/b/c"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
                         {"a": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/y"}])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_bad_pointer_in_op_wrapped_as_patch_error(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


if __name__ == "__main__":
    unittest.main()
