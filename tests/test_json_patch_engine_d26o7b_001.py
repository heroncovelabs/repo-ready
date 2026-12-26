import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_001 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde1_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde0_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_escape_order_tilde01_is_tilde1_literal(self):
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class InputNotMutatedTests(unittest.TestCase):
    def test_caller_document_unchanged_after_success(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/1/c", "value": 3},
            {"op": "remove", "path": "/a/0"},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [{"b": 2, "c": 3}]})

    def test_patch_values_are_copied_not_aliased(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_inserts_at_index(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
                         [1, 2])

    def test_add_array_index_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
                         [1])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
                         [1, 3])

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]),
                         [7, 2])

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")


class MoveTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1})

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]),
            [2, 3, 1])

    def test_move_to_same_path_is_noop(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": 1})

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_sibling_with_shared_name_prefix_is_allowed(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1})


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": 1}, "b": {"x": 1}})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_boolean_from_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a is 99 by now
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/x"}])

    def test_dash_not_allowed_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_index_out_of_bounds_for_get_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/5", "value": 1}])

    def test_missing_parent_rejected_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_traversal_through_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_escaped_key_addressed_by_pointer(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1})


if __name__ == "__main__":
    unittest.main()
