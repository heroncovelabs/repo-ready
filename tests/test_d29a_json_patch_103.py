import copy
import dataclasses
import unittest

from repo_ready.d29a_json_patch_103 import (
    MAX_DEPTH,
    OPERATIONS,
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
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

    def test_add_array_append_with_dash(self):
        self.assertEqual(apply_patch({"l": [1]}, [add("/l/-", 2)]), {"l": [1, 2]})

    def test_add_array_at_length_is_allowed(self):
        self.assertEqual(apply_patch([1], [add("/1", 2)]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [add("", [1, 2])]), [1, 2])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [remove("/a")]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [remove("/l/0")]), {"l": [2, 3]})

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("/a", "x")]), {"a": "x"})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [replace("/1", 5)]), [1, 5])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("", None)]), None)

    def test_test_passes_and_leaves_document_unchanged(self):
        self.assertEqual(apply_patch({"a": [1]}, [op_test("/a", [1])]), {"a": [1]})

    def test_operations_apply_in_order(self):
        result = apply_patch({"l": []}, [add("/l/-", 1), add("/l/-", 2), remove("/l/0")])
        self.assertEqual(result, {"l": [2]})

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_empty_document_and_scalar_documents(self):
        self.assertEqual(apply_patch({}, [add("/a", 1)]), {"a": 1})
        self.assertEqual(apply_patch(None, [replace("", 3)]), 3)
        self.assertEqual(apply_patch(5, [op_test("", 5)]), 5)

    def test_patch_operation_objects_are_accepted(self):
        result = apply_patch({}, [PatchOperation("add", "/a", 1)])
        self.assertEqual(result, {"a": 1})

    def test_tuple_patch_is_accepted(self):
        self.assertEqual(apply_patch({}, (add("/a", 1),)), {"a": 1})

    def test_pointer_escapes_tilde_one_and_tilde_zero(self):
        doc = {"a/b": 1, "m~n": 2}
        self.assertEqual(apply_patch(doc, [replace("/a~1b", 10)]), {"a/b": 10, "m~n": 2})
        self.assertEqual(apply_patch(doc, [replace("/m~0n", 20)]), {"a/b": 1, "m~n": 20})

    def test_escape_order_tilde_one_literal(self):
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(apply_patch({"~1": 1}, [replace("/~01", 2)]), {"~1": 2})

    def test_empty_key_is_addressable(self):
        self.assertEqual(apply_patch({"": 1}, [replace("/", 2)]), {"": 2})

    def test_nested_paths(self):
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(
            apply_patch(doc, [replace("/a/b/0/c", 2), add("/a/b/-", {"c": 3})]),
            {"a": {"b": [{"c": 2}, {"c": 3}]}},
        )

    def test_null_value_is_a_real_value(self):
        self.assertEqual(apply_patch({}, [add("/a", None)]), {"a": None})
        self.assertEqual(apply_patch({"a": None}, [op_test("/a", None)]), {"a": None})

    def test_operation_set_is_fixed(self):
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class TestAtomicity(unittest.TestCase):
    def test_input_document_unchanged_after_success(self):
        doc = {"l": [1, {"x": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [add("/l/-", 3), replace("/l/1/x", 9), remove("/l/0")])
        self.assertEqual(doc, snapshot)

    def test_input_document_unchanged_after_failure(self):
        doc = {"l": [1, {"x": 2}]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, [add("/l/-", 3), replace("/l/1/x", 9), op_test("/l/0", 99)])
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_discards_earlier_changes(self):
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({"a": 1}, [replace("/a", 2), remove("/missing")])
        self.assertIn("operation 1", str(ctx.exception))

    def test_result_is_independent_of_patch_values(self):
        value = {"nested": [1]}
        result = apply_patch({}, [add("/a", value)])
        result["a"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_result_does_not_alias_input_document(self):
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [replace("/a/b", 2)])
        result["a"]["b"] = 3
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_patch_operation_value_not_aliased(self):
        value = [1]
        op = PatchOperation("add", "/a", value)
        result = apply_patch({}, [op, add("/a/-", 2)])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(value, [1])

    def test_each_failure_mode_rolls_back(self):
        doc = {"a": [1]}
        bad_patches = [
            [add("/a/-", 2), remove("/nope")],
            [add("/a/-", 2), replace("/a/9", 1)],
            [add("/a/-", 2), op_test("/a", [0])],
            [add("/a/-", 2), remove("")],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch):
                with self.assertRaises(PatchApplyError):
                    apply_patch(doc, patch)
                self.assertEqual(doc, {"a": [1]})


class TestApplyErrors(unittest.TestCase):
    def assertApplyError(self, document, patch):
        with self.assertRaises(PatchApplyError):
            apply_patch(document, patch)

    def test_remove_missing_object_member(self):
        self.assertApplyError({"a": 1}, [remove("/b")])

    def test_replace_missing_object_member(self):
        self.assertApplyError({"a": 1}, [replace("/b", 1)])

    def test_remove_out_of_range_index(self):
        self.assertApplyError([1], [remove("/1")])

    def test_replace_out_of_range_index(self):
        self.assertApplyError([1], [replace("/1", 2)])

    def test_add_past_end_of_array(self):
        self.assertApplyError([1], [add("/2", 2)])

    def test_dash_is_not_valid_for_replace_or_remove(self):
        self.assertApplyError([1], [replace("/-", 2)])
        self.assertApplyError([1], [remove("/-")])
        self.assertApplyError([1], [op_test("/-", 1)])

    def test_missing_intermediate_container(self):
        self.assertApplyError({}, [add("/a/b", 1)])

    def test_descend_into_scalar(self):
        self.assertApplyError({"a": 1}, [add("/a/b", 1)])

    def test_array_index_with_leading_zero(self):
        self.assertApplyError([1, 2], [replace("/01", 3)])

    def test_negative_or_non_numeric_array_index(self):
        self.assertApplyError([1, 2], [replace("/-1", 3)])
        self.assertApplyError([1, 2], [replace("/x", 3)])

    def test_huge_array_index_is_out_of_range(self):
        self.assertApplyError([1], [replace("/" + "9" * 40, 3)])

    def test_test_mismatch(self):
        self.assertApplyError({"a": 1}, [op_test("/a", 2)])

    def test_test_missing_member(self):
        self.assertApplyError({"a": 1}, [op_test("/b", 1)])

    def test_test_is_strict_about_booleans_and_numbers(self):
        self.assertApplyError({"a": True}, [op_test("/a", 1)])
        self.assertApplyError({"a": 0}, [op_test("/a", False)])

    def test_test_is_strict_about_strings_and_null(self):
        self.assertApplyError({"a": "1"}, [op_test("/a", 1)])
        self.assertApplyError({"a": None}, [op_test("/a", 0)])

    def test_root_remove_rejected(self):
        self.assertApplyError({"a": 1}, [remove("")])

    def test_root_test_mismatch(self):
        self.assertApplyError([1], [op_test("", [2])])

    def test_error_message_names_operation(self):
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [add("/a", 1), remove("/zzz")])
        self.assertIn("operation 1", str(ctx.exception))
        self.assertIn("/zzz", str(ctx.exception))

    def test_apply_error_is_json_patch_error(self):
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))


class TestPointerValidation(unittest.TestCase):
    def assertInvalid(self, path):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "test", "path": path, "value": 1}])

    def test_path_must_start_with_slash(self):
        self.assertInvalid("a")
        self.assertInvalid("a/b")

    def test_bad_escape_sequences(self):
        self.assertInvalid("/a~2")
        self.assertInvalid("/a~")
        self.assertInvalid("/~")

    def test_path_must_be_str(self):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "test", "path": ["a"], "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "test", "path": None, "value": 1}])


class TestRecordValidation(unittest.TestCase):
    def assertInvalidPatch(self, patch):
        with self.assertRaises(InvalidPatchError):
            parse_patch(patch)

    def test_patch_must_be_list_or_tuple(self):
        self.assertInvalidPatch({"op": "add", "path": "/a", "value": 1})
        self.assertInvalidPatch("add")
        self.assertInvalidPatch(None)
        self.assertInvalidPatch(b"[]")

    def test_record_must_be_mapping(self):
        self.assertInvalidPatch(["add /a 1"])
        self.assertInvalidPatch([None])

    def test_missing_op_or_path(self):
        self.assertInvalidPatch([{"path": "/a", "value": 1}])
        self.assertInvalidPatch([{"op": "add", "value": 1}])

    def test_unknown_operation_names(self):
        for name in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(name=name):
                self.assertInvalidPatch([{"op": name, "path": "", "value": 1}])

    def test_unhashable_operation_name(self):
        self.assertInvalidPatch([{"op": ["add"], "path": "", "value": 1}])
        self.assertInvalidPatch([{"op": {"add": 1}, "path": "", "value": 1}])

    def test_from_member_rejected(self):
        self.assertInvalidPatch([{"op": "add", "path": "/b", "from": "/a", "value": 1}])

    def test_unknown_members_rejected(self):
        self.assertInvalidPatch([{"op": "remove", "path": "/a", "extra": 1}])

    def test_value_required_for_value_operations(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                self.assertInvalidPatch([{"op": op, "path": "/a"}])

    def test_remove_must_not_carry_value(self):
        self.assertInvalidPatch([{"op": "remove", "path": "/a", "value": 1}])
        self.assertInvalidPatch([{"op": "remove", "path": "/a", "value": None}])

    def test_non_str_member_name(self):
        self.assertInvalidPatch([{1: "x", "op": "remove", "path": "/a"}])

    def test_error_message_names_record_index(self):
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([remove("/a"), {"op": "bogus", "path": ""}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_patch_operation_validates_itself(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("move", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation(["add"], "/a", 1)

    def test_patch_operation_is_frozen(self):
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"

    def test_parse_returns_tuple_in_order(self):
        ops = parse_patch([remove("/a"), add("/b", 1)])
        self.assertEqual(
            ops,
            (PatchOperation("remove", "/a"), PatchOperation("add", "/b", 1)),
        )
        self.assertIsInstance(ops, tuple)

    def test_parse_of_empty_patch(self):
        self.assertEqual(parse_patch([]), ())


class TestValueValidation(unittest.TestCase):
    def assertInvalidValue(self, value):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_nan_and_infinity_rejected(self):
        self.assertInvalidValue(float("nan"))
        self.assertInvalidValue(float("inf"))
        self.assertInvalidValue(float("-inf"))

    def test_non_json_types_rejected(self):
        self.assertInvalidValue({1, 2})
        self.assertInvalidValue((1, 2))
        self.assertInvalidValue(b"x")
        self.assertInvalidValue(object())

    def test_non_str_dict_key_rejected(self):
        self.assertInvalidValue({1: "x"})
        self.assertInvalidValue({"ok": {None: 1}})

    def test_huge_integer_is_accepted_without_overflow(self):
        big = 10**400
        self.assertEqual(apply_patch({}, [add("/a", big)]), {"a": big})
        self.assertTrue(json_equal(big, 10**400))
        self.assertFalse(json_equal(big, 1.0))

    def test_huge_integer_in_test_does_not_overflow(self):
        big = 10**400
        self.assertEqual(apply_patch({"a": big}, [op_test("/a", big)]), {"a": big})
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": big}, [op_test("/a", 1.0)])

    def test_bool_is_kept_as_bool(self):
        self.assertIsInstance(apply_patch({}, [add("/a", True)])["a"], bool)

    def test_depth_limit_enforced(self):
        nested = []
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        self.assertInvalidValue(nested)

    def test_depth_at_limit_is_accepted(self):
        nested = []
        for _ in range(MAX_DEPTH - 2):
            nested = [nested]
        parse_patch([{"op": "add", "path": "/a", "value": nested}])

    def test_cyclic_value_rejected(self):
        cyc = []
        cyc.append(cyc)
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": cyc}])

    def test_document_must_be_json(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": {1, 2}}, [])
        with self.assertRaises(InvalidPatchError):
            apply_patch({1: "a"}, [])

    def test_document_depth_limit(self):
        nested = []
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        with self.assertRaises(InvalidPatchError):
            apply_patch(nested, [])

    def test_patch_argument_must_be_sequence_of_records(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, "")
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, 0)


class TestJsonEqual(unittest.TestCase):
    def test_equal_scalars(self):
        self.assertTrue(json_equal(None, None))
        self.assertTrue(json_equal("a", "a"))
        self.assertTrue(json_equal(True, True))

    def test_bool_never_equals_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(False, 0))
        self.assertFalse(json_equal(1, True))

    def test_int_and_float_compare_numerically(self):
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 1.5))

    def test_none_never_equals_falsy(self):
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, ""))
        self.assertFalse(json_equal(None, []))

    def test_string_never_equals_number(self):
        self.assertFalse(json_equal("1", 1))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal([1, 2], (1, 2)))

    def test_list_never_equals_dict(self):
        self.assertFalse(json_equal([], {}))


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self):
        doc = {"z": [1, 2], "a": {"k": "v"}}
        patch = [add("/a/n", 1), remove("/z/0"), add("/z/-", 9)]
        first = apply_patch(doc, patch)
        for _ in range(3):
            self.assertEqual(apply_patch(doc, patch), first)

    def test_object_key_order_follows_insertion(self):
        result = apply_patch({"b": 1}, [add("/a", 2), add("/c", 3)])
        self.assertEqual(list(result), ["b", "a", "c"])


if __name__ == "__main__":
    unittest.main()
