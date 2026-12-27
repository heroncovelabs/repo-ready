import copy
import unittest

from repo_ready.json_patch_engine_d27n2_111 import (
    JsonPatchError,
    PointerError,
    apply_patch,
    json_equal,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_simple_tokens(self):
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape_tilde_one_and_tilde_zero(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_order_tilde_zero_one(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_missing_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~2b")
        with self.assertRaises(PointerError):
            parse_pointer("/a~")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer(None)


class TraversalTests(unittest.TestCase):
    def test_get_nested_via_test_op(self):
        doc = {"a": [{"b": 1}]}
        apply_patch(doc, [{"op": "test", "path": "/a/0/b", "value": 1}])

    def test_input_not_mutated(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": {"x": [1]}},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": "z"},
        ]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": ["z", 2, {"x": [1]}], "b": {}})

    def test_value_inserted_is_copied(self):
        value = {"k": [1]}
        patch = [{"op": "add", "path": "/n", "value": value}]
        result = apply_patch({}, patch)
        result["n"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_escaped_keys_addressed(self):
        doc = {"a/b": {"m~n": 1}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": {"m~n": 2}})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": 1}]), {"x": 1})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(
            apply_patch({"x": 1}, [{"op": "add", "path": "/x", "value": 2}]), {"x": 2}
        )

    def test_add_array_insert_middle(self):
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_append_with_dash(self):
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_at_length_allowed(self):
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_root(self):
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": {}}]), {})

    def test_move_object_member(self):
        result = apply_patch({"a": {"v": 1}}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"b": {"v": 1}})

    def test_move_array_element(self):
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_onto_self_is_noop(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "move", "from": "/0", "path": "/0"}]), [1, 2])

    def test_copy_object_member(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self):
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_test_op_passes(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1}
        )

    def test_test_op_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_compares_structurally(self):
        apply_patch({"a": {"b": [1, "x"]}}, [{"op": "test", "path": "/a", "value": {"b": [1, "x"]}}])

    def test_test_op_bool_not_equal_to_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_json_equal_distinguishes_types(self):
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal({"a": [1]}, {"a": [1]}))


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_move_does_not_partially_apply(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/missing/x"}])
        self.assertEqual(doc, {"a": 1})

    def test_error_reports_operation_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/x", "value": 1}, {"op": "remove", "path": "/nope"}])
        self.assertIn("operation 1", str(ctx.exception))


class ArrayIndexTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_index_with_trailing_newline_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/1\n", "value": 0}])

    def test_index_with_plus_sign_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/+1", "value": 0}])

    def test_index_out_of_range_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_index_out_of_range_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_index_out_of_range_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_dash_rejected_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_dash_rejected_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_dash_rejected_for_test(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_missing_parent(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_move_missing_parent(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_remove_missing_member(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_replace_missing_member(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_traverse_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class MoveIntoDescendantTests(unittest.TestCase):
    def test_move_into_own_child_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_prefix_lookalike_is_allowed(self):
        # "/ab" is not a descendant of "/a".
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})


class PatchValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frob", "path": "/a"}])

    def test_missing_value_rejected(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_rejected(self):
        for op in ("move", "copy"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])


if __name__ == "__main__":
    unittest.main()
