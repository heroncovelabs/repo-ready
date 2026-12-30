import copy
import dataclasses
import unittest

from repo_ready.d30a_json_patch_043 import (
    MAX_DEPTH,
    NO_VALUE,
    OPERATIONS,
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_pointer,
    validate_json,
)


def add(path, value):
    return {"op": "add", "path": path, "value": value}


def replace(path, value):
    return {"op": "replace", "path": path, "value": value}


def remove(path):
    return {"op": "remove", "path": path}


def op_test(path, value):
    return {"op": "test", "path": path, "value": value}


class TestHappyPaths(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [add("/b", 2)]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [add("/a", 9)]), {"a": 9})

    def test_add_array_element_at_index(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [add("/l/1", 2)]), {"l": [1, 2, 3]})

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch({"l": [1]}, [add("/l/-", 2)]), {"l": [1, 2]})

    def test_add_array_at_length_inserts_at_end(self):
        self.assertEqual(apply_patch([1], [add("/1", 2)]), [1, 2])

    def test_add_nested_object_under_existing_parent(self):
        self.assertEqual(
            apply_patch({"a": {}}, [add("/a/b", {"c": [True]})]),
            {"a": {"b": {"c": [True]}}},
        )

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [remove("/a")]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [remove("/l/0")]), {"l": [2, 3]})

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("/a", "x")]), {"a": "x"})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [replace("/1", 5)]), [1, 5])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("", [1])]), [1])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [add("", "text")]), "text")

    def test_test_passes_and_patch_continues(self):
        result = apply_patch({"a": 1}, [op_test("/a", 1), add("/b", 2)])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_test_whole_document_with_empty_path(self):
        self.assertEqual(apply_patch({"a": [1]}, [op_test("", {"a": [1]})]), {"a": [1]})

    def test_operations_apply_in_order(self):
        result = apply_patch({"l": []}, [add("/l/-", 1), add("/l/-", 2), remove("/l/0")])
        self.assertEqual(result, {"l": [2]})

    def test_null_value_is_a_valid_value(self):
        self.assertEqual(apply_patch({}, [add("/a", None)]), {"a": None})

    def test_empty_operations_returns_copy_of_document(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_tuple_of_operations_is_accepted(self):
        self.assertEqual(apply_patch({}, (add("/a", 1),)), {"a": 1})

    def test_patch_operation_objects_are_accepted(self):
        op = PatchOperation("add", "/a", 1)
        self.assertEqual(apply_patch({}, [op]), {"a": 1})

    def test_empty_document_root_list_and_scalar(self):
        self.assertEqual(apply_patch([], [add("/-", 1)]), [1])
        self.assertEqual(apply_patch(5, [replace("", 6)]), 6)

    def test_empty_string_key_is_a_real_key(self):
        self.assertEqual(apply_patch({}, [add("/", 1)]), {"": 1})


class TestPointerEscapes(unittest.TestCase):
    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(apply_patch({"a/b": 1}, [replace("/a~1b", 2)]), {"a/b": 2})

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(apply_patch({"m~n": 1}, [replace("/m~0n", 2)]), {"m~n": 2})

    def test_escape_order_is_tilde_one_before_tilde_zero(self):
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_parse_pointer_root_and_empty_token(self):
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/"), ("a", ""))

    def test_pointer_without_leading_slash_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer("/a~")

    def test_pointer_must_be_str(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer(None)
        with self.assertRaises(InvalidPatchError):
            parse_pointer(("a",))


class TestAtomicRollback(unittest.TestCase):
    def test_failing_operation_raises_and_leaves_input_unchanged(self):
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, [add("/a/-", 3), replace("/b/c", 2), remove("/missing")])
        self.assertEqual(doc, before)

    def test_earlier_operations_are_discarded_on_failure(self):
        doc = {"a": 1}
        ops = [add("/b", 2), op_test("/a", 99)]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, ops)
        self.assertEqual(doc, {"a": 1})

    def test_error_names_failing_operation_index(self):
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [add("/a", 1), remove("/nope")])
        self.assertIn("operation 1", str(ctx.exception))

    def test_result_does_not_alias_input(self):
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [add("/a/b/-", 2)])
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(result, {"a": {"b": [1, 2]}})

    def test_inserted_value_is_copied_from_patch(self):
        value = {"x": [1]}
        ops = [add("/a", value)]
        result = apply_patch({}, ops)
        value["x"].append(2)
        self.assertEqual(result, {"a": {"x": [1]}})

    def test_value_mutation_after_patch_construction_is_not_seen(self):
        value = [1]
        op = PatchOperation("add", "/a", value)
        value.append(2)
        self.assertEqual(op.value, [1])


class TestApplyErrors(unittest.TestCase):
    def test_add_under_missing_parent(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [add("/a/b", 1)])

    def test_remove_missing_object_member(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [remove("/b")])

    def test_replace_missing_object_member(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [replace("/b", 1)])

    def test_remove_root_is_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [remove("")])

    def test_test_mismatch_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op_test("/a", 2)])

    def test_test_missing_path_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [op_test("/a", None)])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op_test("/a", True)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": True}, [op_test("/a", 1)])

    def test_test_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [op_test("/a", 1.0)]), {"a": 1})

    def test_test_compares_nested_structures(self):
        apply_patch({"a": [{"b": 1}]}, [op_test("/a", [{"b": 1}])])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": [{"b": 1}]}, [op_test("/a", [{"b": 1, "c": 2}])])

    def test_non_numeric_value_never_equals_string_or_null(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": "1"}, [op_test("/a", 1)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": None}, [op_test("/a", "null")])

    def test_array_index_past_end_for_add(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [add("/2", 1)])

    def test_array_index_out_of_range_for_replace_and_remove(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/1", 1)])
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [remove("/1")])

    def test_remove_from_empty_array(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([], [remove("/0")])

    def test_dash_is_not_valid_for_replace_remove_or_traversal(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/-", 2)])
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [remove("/-")])
        with self.assertRaises(PatchApplyError):
            apply_patch([[1]], [add("/-/0", 2)])

    def test_leading_zero_index_is_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1, 2], [replace("/01", 3)])

    def test_non_digit_index_is_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/x", 3)])
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/-1", 3)])

    def test_huge_index_string_is_out_of_range_not_overflow(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/" + "9" * 5000, 3)])

    def test_traversing_into_scalar_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [add("/a/b", 2)])

    def test_traversing_missing_intermediate_list_index_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": []}, [add("/l/0/x", 1)])


class TestMalformedOperations(unittest.TestCase):
    def test_operations_must_be_list_or_tuple(self):
        for bad in (None, {"op": "add"}, "add", 5, iter([add("/a", 1)])):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, bad)

    def test_record_must_be_mapping(self):
        for bad in (None, [], "add", 3, ("add", "/a", 1)):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [bad])

    def test_missing_op_or_path(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_for_add_replace_test(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": op, "path": "/a"}])

    def test_value_forbidden_for_remove(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])

    def test_unknown_members_are_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_str_member_name_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, 3: 4}])

    def test_unsupported_op_names_are_rejected(self):
        for op in ("move", "copy", "ADD", "", "_add"):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": op, "path": "/a", "value": 1}])

    def test_op_must_be_str(self):
        for op in (None, 1, ["add"], ("add",)):
            with self.subTest(op=repr(op)):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": op, "path": "/a", "value": 1}])

    def test_path_must_be_str(self):
        for path in (None, 0, ["a"], b"/a"):
            with self.subTest(path=repr(path)):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": "add", "path": path, "value": 1}])

    def test_bad_pointer_in_operation_is_invalid_patch(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("a", 1)])

    def test_error_names_operation_index_for_malformed_record(self):
        with self.assertRaises(InvalidPatchError) as ctx:
            apply_patch({}, [add("/a", 1), {"op": "bogus", "path": "/a"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_malformed_later_operation_rejected_before_any_application(self):
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [add("/b", 2), {"op": "add", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})

    def test_patch_operation_must_be_valid(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("nope", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "bad", 1)

    def test_patch_operation_is_frozen(self):
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"

    def test_patch_operation_remove_has_no_value_sentinel(self):
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, NO_VALUE)


class TestInvalidValues(unittest.TestCase):
    def test_nan_and_infinity_rejected_in_patch_value(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [add("/a", bad)])

    def test_nan_and_infinity_rejected_in_document(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": float("nan")}, [])

    def test_nested_non_finite_float_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", [{"b": float("inf")}])])

    def test_unsupported_python_types_rejected(self):
        for bad in ({1, 2}, (1, 2), b"x", object(), 1j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [add("/a", bad)])

    def test_tuple_inside_value_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", [(1, 2)])])

    def test_non_str_object_key_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", {1: "x"})])
        with self.assertRaises(InvalidPatchError):
            apply_patch({1: "x"}, [])

    def test_unsupported_type_in_document_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": {1, 2}}, [])

    def test_huge_int_is_accepted_without_overflow(self):
        big = 10**400
        self.assertEqual(apply_patch({}, [add("/a", big)]), {"a": big})
        self.assertEqual(apply_patch({"a": big}, [op_test("/a", big)]), {"a": big})

    def test_huge_int_compared_with_float_does_not_overflow(self):
        self.assertFalse(json_equal(10**400, 1.0))

    def test_cyclic_structure_is_rejected_by_depth_limit(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", cyclic)])

    def test_depth_limit_boundary(self):
        def nested(levels):
            value = 0
            for _ in range(levels):
                value = [value]
            return value

        validate_json(nested(MAX_DEPTH - 1))
        with self.assertRaises(InvalidPatchError):
            validate_json(nested(MAX_DEPTH + 5))

    def test_invalid_document_checked_even_with_no_operations(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": object()}, [])

    def test_empty_string_and_zero_and_false_are_valid_values(self):
        for value in ("", 0, False, [], {}):
            with self.subTest(value=repr(value)):
                self.assertEqual(apply_patch({}, [add("/a", value)]), {"a": value})

    def test_sentinel_is_not_a_json_value(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", NO_VALUE)

    def test_empty_values_are_not_treated_as_missing(self):
        self.assertEqual(PatchOperation("add", "/a", []).value, [])
        self.assertEqual(PatchOperation("add", "/a", "").value, "")
        self.assertIs(PatchOperation("add", "/a", False).value, False)


class TestInvalidInputsNotGiven(unittest.TestCase):
    def test_none_document_is_a_valid_json_null(self):
        self.assertEqual(apply_patch(None, [add("", 1)]), 1)

    def test_none_operations_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)

    def test_empty_list_operations_is_not_replaced_by_default(self):
        self.assertEqual(apply_patch([1], []), [1])


class TestJsonEqual(unittest.TestCase):
    def test_equal_scalars(self):
        self.assertTrue(json_equal("a", "a"))
        self.assertTrue(json_equal(None, None))
        self.assertTrue(json_equal(2, 2.0))

    def test_unequal_scalars(self):
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, ""))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal(1, True))

    def test_lists_compare_by_length_and_items(self):
        self.assertTrue(json_equal([1, [2]], [1, [2]]))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertFalse(json_equal([1, 2], [2, 1]))

    def test_objects_compare_by_keys_and_values(self):
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal({"a": 1}, {"a": True}))

    def test_list_versus_object_is_unequal(self):
        self.assertFalse(json_equal([], {}))


class TestValidateJson(unittest.TestCase):
    def test_accepts_all_json_types(self):
        validate_json({"a": [None, True, 1, 1.5, "s", {"b": []}]})

    def test_error_names_location(self):
        with self.assertRaises(InvalidPatchError) as ctx:
            validate_json({"a": [1, object()]}, what="doc")
        self.assertIn("doc.a[1]", str(ctx.exception))


class TestPatchOperationDataclass(unittest.TestCase):
    def test_fields_and_copy_of_value(self):
        value = {"k": [1]}
        op = PatchOperation("replace", "/a", value)
        value["k"].append(2)
        self.assertEqual(op.op, "replace")
        self.assertEqual(op.path, "/a")
        self.assertEqual(op.value, {"k": [1]})

    def test_operations_constant_lists_all_four(self):
        self.assertEqual(set(OPERATIONS), {"add", "remove", "replace", "test"})


class TestDeterminism(unittest.TestCase):
    def test_same_input_gives_same_output_and_key_order(self):
        doc = {"z": 1, "a": 2}
        ops = [add("/m", 3), remove("/z"), add("/b", 4)]
        first = apply_patch(doc, ops)
        second = apply_patch(doc, ops)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["a", "m", "b"])

    def test_repeated_application_does_not_leak_state(self):
        ops = [add("/l/-", 1)]
        doc = {"l": []}
        self.assertEqual(apply_patch(doc, ops), {"l": [1]})
        self.assertEqual(apply_patch(doc, ops), {"l": [1]})
        self.assertEqual(doc, {"l": []})


class TestErrorHierarchy(unittest.TestCase):
    def test_errors_are_value_errors_under_one_base(self):
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
