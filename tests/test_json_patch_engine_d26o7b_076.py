import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_076 import (
    PatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointerEscaping(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_one_literal(self):
        # "~01" must decode to "~1" (not "/"): ~0 -> ~ then 1 stays literal.
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        original = "a/b~c~1/"
        self.assertEqual(unescape_token(escape_token(original)), original)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PatchError):
            unescape_token("a~")

    def test_parse_pointer_root_is_empty_list(self):
        self.assertEqual(parse_pointer(""), [])

    def test_parse_pointer_requires_leading_slash(self):
        with self.assertRaises(PatchError):
            parse_pointer("a/b")


class TestPointerTraversal(unittest.TestCase):
    def test_resolve_nested_dict_and_list(self):
        doc = {"a": [{"b": 1}, {"b": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a/1/b"), 2)

    def test_resolve_escaped_keys(self):
        doc = {"a/b": {"m~n": 7}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 7)

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, 2, {"x": 3}]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/2/x")
        self.assertEqual(doc, before)

    def test_apply_does_not_mutate_input_document_or_patch(self):
        doc = {"a": [1, {"b": 2}]}
        patch = [{"op": "replace", "path": "/a/1/b", "value": {"c": [3]}}]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, {"b": {"c": [3]}}]})
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)

    def test_applied_values_are_copied_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAddOperation(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_inserts_at_index(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_index_equal_to_length_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element_shifts(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zzz"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class TestMoveOperation(unittest.TestCase):
    def test_move_dict_member(self):
        self.assertEqual(
            apply_patch({"a": 1, "b": {}}, [{"op": "move", "from": "/a", "path": "/b/c"}]),
            {"b": {"c": 1}},
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]),
            [2, 3, 1],
        )

    def test_move_onto_own_path_is_noop(self):
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc)

    def test_move_prefix_into_own_descendant_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_into_descendant_does_not_mutate_input(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/x"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/nope", "path": "/b"}])


class TestCopyOperation(unittest.TestCase):
    def test_copy_dict_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": 1, "b": 1},
        )

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/x", "path": "/b"}])


class TestTestOperation(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc)

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_distinguishes_nested_bool_from_number(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_test_compares_objects_structurally(self):
        doc = {"a": {"x": [1, 2]}}
        apply_patch(doc, [{"op": "test", "path": "/a", "value": {"x": [1, 2]}}])
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": {"x": [1]}}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "b": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/b/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},  # fails: a is 1
            {"op": "remove", "path": "/b"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_op_returns_no_partial_result(self):
        doc = {"a": 1}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1})

    def test_error_reports_failing_operation_index(self):
        with self.assertRaises(PatchError) as ctx:
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 9},
            ])
        self.assertIn("operation 1", str(ctx.exception))


class TestEdgeErrors(unittest.TestCase):
    def test_list_index_out_of_range_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/2", "value": 0}])

    def test_list_add_beyond_length_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_leading_zero_index_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_dash_rejected_for_replace(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_missing_parent_rejected_on_add(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_missing_intermediate_on_resolve_rejected(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/b/c")

    def test_traverse_into_scalar_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_patch_must_be_list(self):
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_pointer_without_leading_slash_rejected_in_patch(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])

    def test_empty_patch_returns_copy_of_document(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
