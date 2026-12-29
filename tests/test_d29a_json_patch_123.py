import copy
import dataclasses
import math
import unittest

from repo_ready.d29a_json_patch_123 import (
    MAX_DEPTH,
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    apply_patch,
    parse_operations,
    parse_pointer,
)


def add(path, value):
    return {"op": "add", "path": path, "value": value}


def replace(path, value):
    return {"op": "replace", "path": path, "value": value}


def remove(path):
    return {"op": "remove", "path": path}


def op_test(path, value):
    return {"op": "test", "path": path, "value": value}


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self):
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_root_slash_is_empty_key(self):
        self.assertEqual(parse_pointer("/"), ("",))

    def test_escapes_unescape_tilde1_before_tilde0(self):
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_path_without_leading_slash_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self):
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)

    def test_non_str_path_is_rejected(self):
        for bad in (None, 1, b"/a", ["/a"]):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)


class TestAddOperation(unittest.TestCase):
    def test_add_member_to_object(self):
        self.assertEqual(apply_patch({"a": 1}, [add("/b", 2)]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [add("/a", 9)]), {"a": 9})

    def test_add_inserts_into_array_at_index(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [add("/l/1", 2)]), {"l": [1, 2, 3]})

    def test_add_at_array_end_index_is_allowed(self):
        self.assertEqual(apply_patch([1, 2], [add("/2", 3)]), [1, 2, 3])

    def test_dash_appends_to_array(self):
        self.assertEqual(apply_patch({"l": [1]}, [add("/l/-", 2)]), {"l": [1, 2]})

    def test_add_at_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [add("", [1])]), [1])

    def test_add_missing_parent_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [add("/a/b", 1)])

    def test_add_index_past_end_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [add("/5", 1)])

    def test_add_into_scalar_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [add("/a/b", 1)])

    def test_add_to_scalar_root_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch(5, [add("/x", 1)])

    def test_add_null_value_is_allowed(self):
        self.assertEqual(apply_patch({}, [add("/a", None)]), {"a": None})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [remove("/a")]), {"b": 2})

    def test_remove_array_element_shifts_rest(self):
        self.assertEqual(apply_patch([1, 2, 3], [remove("/0")]), [2, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [remove("/b")])

    def test_remove_array_index_out_of_range_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [remove("/1")])

    def test_remove_whole_document_is_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [remove("")])

    def test_remove_with_value_is_invalid_record(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("/a", "x")]), {"a": "x"})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [replace("/1", 9)]), [1, 9])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("", 7)]), 7)

    def test_replace_missing_member_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [replace("/a", 1)])

    def test_replace_at_dash_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [replace("/-", 2)])


class TestTestOperation(unittest.TestCase):
    def test_matching_test_leaves_document_unchanged(self):
        self.assertEqual(apply_patch({"a": [1, {"b": "c"}]}, [op_test("/a", [1, {"b": "c"}])]),
                         {"a": [1, {"b": "c"}]})

    def test_mismatched_test_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op_test("/a", 2)])

    def test_test_missing_path_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [op_test("/a", None)])

    def test_test_whole_document(self):
        self.assertEqual(apply_patch([1], [op_test("", [1])]), [1])

    def test_bool_does_not_equal_number(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op_test("/a", True)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 0}, [op_test("/a", False)])

    def test_int_equals_float_with_same_value(self):
        self.assertEqual(apply_patch({"a": 1}, [op_test("/a", 1.0)]), {"a": 1})

    def test_null_and_empty_containers_compare_strictly(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": None}, [op_test("/a", [])])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": []}, [op_test("/a", {})])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": {"x": 1}}, [op_test("/a", {"x": 1, "y": 2})])

    def test_list_length_mismatch_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": [1, 2]}, [op_test("/a", [1])])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_document_untouched(self):
        document = {"a": {"b": [1, 2]}}
        snapshot = copy.deepcopy(document)
        patch = [add("/a/b/-", 3), remove("/a/b/0"), remove("/missing")]
        with self.assertRaises(PatchApplyError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_failed_test_rolls_back_earlier_operations(self):
        document = {"x": 1}
        with self.assertRaises(PatchApplyError):
            apply_patch(document, [add("/y", 2), op_test("/x", 99)])
        self.assertEqual(document, {"x": 1})

    def test_result_does_not_alias_input(self):
        value = {"k": [1]}
        document = {}
        result = apply_patch(document, [add("/a", value)])
        value["k"].append(2)
        result["a"]["k"].append(3)
        self.assertEqual(value, {"k": [1, 2]})
        self.assertEqual(document, {})

    def test_document_returned_unchanged_for_empty_patch(self):
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_operations_apply_in_order(self):
        result = apply_patch({"l": []}, [add("/l/-", 1), add("/l/-", 2), replace("/l/0", 5)])
        self.assertEqual(result, {"l": [5, 2]})


class TestPatchValidation(unittest.TestCase):
    def test_patch_must_be_list(self):
        for bad in ({}, (), "x", None, 1):
            with self.subTest(patch=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, bad)

    def test_empty_patch_is_valid(self):
        self.assertEqual(parse_operations([]), ())

    def test_record_must_be_mapping(self):
        for bad in ([["op", "add"]], ["add"], [None]):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_operations(bad)

    def test_record_requires_op_and_path(self):
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "add", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"path": "/a", "value": 1}])

    def test_value_required_for_add_replace_test(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_operations([{"op": op, "path": "/a"}])

    def test_unknown_op_is_rejected(self):
        for bad in ("move", "copy", "ADD", "", None, 1, ["add"]):
            with self.subTest(op=bad), self.assertRaises(InvalidPatchError):
                parse_operations([{"op": bad, "path": "", "value": 1}])

    def test_unexpected_keys_are_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "remove", "path": "/a", "extra": 1}])

    def test_non_str_record_keys_are_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "remove", "path": "/a", 1: "x"}])

    def test_non_str_path_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "remove", "path": None}])

    def test_invalid_pointer_in_record_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": "remove", "path": "a"}])

    def test_error_names_operation_index(self):
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_operations([op_test("/a", 1), {"op": "nope", "path": ""}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_non_json_value_is_rejected(self):
        for bad in ((1, 2), {1, 2}, object(), b"x"):
            with self.subTest(value=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [add("/a", bad)])

    def test_non_finite_floats_are_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [add("/a", bad)])

    def test_non_finite_document_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": math.nan}, [])

    def test_non_str_dict_key_in_value_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", {1: "x"})])

    def test_non_json_document_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": (1,)}, [])

    def test_huge_integers_are_accepted_without_overflow(self):
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [add("/a", big)]), {"a": big})
        self.assertEqual(apply_patch({"a": big}, [op_test("/a", big)]), {"a": big})

    def test_nesting_depth_limit(self):
        deep = 1
        for _ in range(MAX_DEPTH):
            deep = [deep]
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [add("/a", deep)])
        with self.assertRaises(InvalidPatchError):
            apply_patch(deep, [])

    def test_nesting_at_limit_is_accepted(self):
        value = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertEqual(apply_patch([], [add("/-", value)]), [value])

    def test_mixing_operation_objects_and_records_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [PatchOperation("remove", "/a"), add("/a", 1)])

    def test_non_list_patch_with_operation_objects_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, PatchOperation("remove", "/a"))


class TestPatchOperation(unittest.TestCase):
    def test_valid_operations_are_frozen_dataclasses(self):
        operation = PatchOperation("add", "/a", 1)
        self.assertEqual((operation.op, operation.path, operation.value), ("add", "/a", 1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            operation.path = "/b"

    def test_remove_operation_takes_no_value(self):
        operation = PatchOperation("remove", "/a")
        self.assertEqual(apply_patch({"a": 1}, [operation]), {})

    def test_remove_with_value_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)

    def test_value_operations_require_value(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("test", "/a")

    def test_unsupported_op_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("move", "/a", 1)

    def test_invalid_path_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("replace", "a", 1)

    def test_invalid_value_is_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", math.inf)

    def test_operation_objects_apply_like_records(self):
        operations = [PatchOperation("add", "/b", [1]), PatchOperation("add", "/b/-", 2)]
        self.assertEqual(apply_patch({}, operations), {"b": [1, 2]})


class TestErrorHierarchy(unittest.TestCase):
    def test_all_errors_share_base_class(self):
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_apply_failure_is_not_invalid_patch(self):
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [remove("/a")])
        self.assertNotIsInstance(ctx.exception, InvalidPatchError)


class TestDeterminism(unittest.TestCase):
    def test_same_inputs_give_same_output(self):
        document = {"z": 1, "a": [1, 2, {"k": None}]}
        patch = [add("/a/-", 3), replace("/z", 2), remove("/a/0")]
        first = apply_patch(document, patch)
        second = apply_patch(document, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a"])


if __name__ == "__main__":
    unittest.main()
