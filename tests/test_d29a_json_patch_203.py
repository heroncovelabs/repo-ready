import unittest

from repo_ready.d29a_json_patch_203 import (
    MISSING,
    SUPPORTED_OPS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_operations,
)


class AddTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_index_equal_length_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_nested_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_array_dash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class TestOpTests(unittest.TestCase):
    def test_test_passes_and_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_mismatch_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_not_equal_to_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_nested_key_order_irrelevant(self) -> None:
        apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}])

    def test_test_nested_mismatch_length(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_test_string_vs_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])


class PointerTests(unittest.TestCase):
    def test_escaped_tilde_and_slash(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 3}]), {"a/b": 3, "m~n": 2})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/m~0n", "value": 4}]), {"a/b": 1, "m~n": 4})

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_trailing_tilde_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~"}])

    def test_pointer_without_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_empty_key_is_valid(self) -> None:
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_index_leading_zero_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/x", "value": 0}])

    def test_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/2"}])

    def test_traverse_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_modify_scalar_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(5, [{"op": "remove", "path": ""}])


class AtomicityTests(unittest.TestCase):
    def test_failure_leaves_input_unchanged_and_raises(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        ops = [
            {"op": "add", "path": "/b", "value": {"nested": [1]}},
            {"op": "replace", "path": "/list/0", "value": 9},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, ops)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        value = {"x": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        result["b"]["x"].append(2)
        result["a"].append(3)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(doc, {"a": [1]})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])


class EmptyAndOrderingTests(unittest.TestCase):
    def test_empty_patch_on_empty_document(self) -> None:
        self.assertEqual(apply_patch({}, []), {})

    def test_operations_applied_in_order(self) -> None:
        ops = [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b", "value": 3},
        ]
        self.assertEqual(apply_patch({}, ops), {"a": 2, "b": 3})

    def test_object_key_order_preserved(self) -> None:
        result = apply_patch({"z": 1, "a": 2}, [{"op": "add", "path": "/m", "value": 3}])
        self.assertEqual(list(result), ["z", "a", "m"])

    def test_patch_objects_accepted(self) -> None:
        op = PatchOperation(op="add", path="/x", value=1)
        self.assertEqual(apply_patch({}, [op]), {"x": 1})

    def test_tuple_of_operations_accepted(self) -> None:
        self.assertEqual(apply_patch([], ({"op": "add", "path": "/-", "value": 1},)), [1])

    def test_supported_ops_constant(self) -> None:
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))


class ValidationTests(unittest.TestCase):
    def test_operations_must_not_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "add")

    def test_operations_must_not_be_mapping(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operations_must_be_iterable(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, 5)

    def test_operation_must_be_mapping(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add /a"])

    def test_unsupported_op_rejected(self) -> None:
        for name in ("move", "copy", "ADD", "", None):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                apply_patch({}, [{"op": name, "path": "", "value": 1}])

    def test_missing_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 1, "value": 1}])

    def test_missing_value_rejected_for_value_ops(self) -> None:
        for name in ("add", "replace", "test"):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [{"op": name, "path": "/a"}])

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_json_value_rejected(self) -> None:
        bad_values = [(1, 2), {1, 2}, float("nan"), float("inf"), b"x", {1: "a"}, object()]
        for value in bad_values:
            with self.subTest(value=repr(value)), self.assertRaises(JsonPatchError):
                apply_patch({}, [{"op": "add", "path": "/a", "value": value}])

    def test_non_json_nested_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {"x": [float("nan")]}}])

    def test_non_json_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1,)}, [])

    def test_non_string_pointer_in_patch_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path=None)  # type: ignore[arg-type]

    def test_patch_operation_requires_value_for_value_ops(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")

    def test_patch_operation_remove_rejects_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)

    def test_patch_operation_unsupported_op(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a")

    def test_patch_operation_invalid_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="a")

    def test_patch_operation_is_frozen(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]
        self.assertIs(op.value, MISSING)


class ParseOperationsTests(unittest.TestCase):
    def test_parses_valid_patch(self) -> None:
        ops = parse_operations(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(ops[0], PatchOperation(op="add", path="/a", value=1))
        self.assertEqual(ops[1], PatchOperation(op="remove", path="/b"))
        self.assertIsInstance(ops, tuple)

    def test_empty_list(self) -> None:
        self.assertEqual(parse_operations([]), ())

    def test_rejects_non_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations({"op": "add"})

    def test_error_names_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_operations([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/b"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_error_for_non_mapping_item(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations([None])

    def test_error_for_invalid_pointer_names_operation(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_operations([{"op": "remove", "path": "nope"}])
        self.assertIn("operation 0", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
