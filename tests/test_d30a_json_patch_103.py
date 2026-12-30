import copy
import dataclasses
import math
import unittest

from repo_ready.d30a_json_patch_103 import (
    MAX_DEPTH,
    OPERATIONS,
    JsonPatchApplyError,
    JsonPatchError,
    JsonPatchTestError,
    JsonPatchValidationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_operations,
)


def op(name, path, value=None, *, with_value=True):
    record = {"op": name, "path": path}
    if with_value:
        record["value"] = value
    return record


class HappyPathTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/b", 2)]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/a", 9)]), {"a": 9})

    def test_add_list_insert_at_index(self):
        self.assertEqual(apply_patch([1, 3], [op("add", "/1", 2)]), [1, 2, 3])

    def test_add_list_append_with_dash(self):
        self.assertEqual(apply_patch([1], [op("add", "/-", 2)]), [1, 2])

    def test_add_list_at_length_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/1", 2)]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "", [1])]), [1])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a", with_value=False)]), {"b": 2})

    def test_remove_list_item(self):
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/1", with_value=False)]), [1, 3])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", "x")]), {"a": "x"})

    def test_replace_list_item(self):
        self.assertEqual(apply_patch([1, 2], [op("replace", "/0", 7)]), [7, 2])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", None)]), None)

    def test_test_success_leaves_document_unchanged(self):
        self.assertEqual(apply_patch({"a": [1]}, [op("test", "/a", [1])]), {"a": [1]})

    def test_operations_apply_in_order(self):
        result = apply_patch(
            {"items": []},
            [
                op("add", "/items/-", "a"),
                op("add", "/items/-", "b"),
                op("replace", "/items/0", "z"),
                op("remove", "/items/1", with_value=False),
            ],
        )
        self.assertEqual(result, {"items": ["z"]})

    def test_nested_paths(self):
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(
            apply_patch(doc, [op("replace", "/a/b/0/c", 2)]),
            {"a": {"b": [{"c": 2}]}},
        )

    def test_empty_operations_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_empty_document_add_member(self):
        self.assertEqual(apply_patch({}, [op("add", "/a", 1)]), {"a": 1})

    def test_accepts_tuple_of_operations(self):
        self.assertEqual(apply_patch([], (op("add", "/-", 1),)), [1])

    def test_accepts_patch_operation_objects(self):
        operation = PatchOperation("add", "/b", 2)
        self.assertEqual(apply_patch({"a": 1}, [operation]), {"a": 1, "b": 2})


class EscapingTests(unittest.TestCase):
    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(apply_patch({"a/b": 1}, [op("replace", "/a~1b", 2)]), {"a/b": 2})

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(apply_patch({"m~n": 1}, [op("replace", "/m~0n", 2)]), {"m~n": 2})

    def test_escape_order_is_not_ambiguous(self):
        # "~01" must be read as "~" followed by "1", not as "/".
        self.assertEqual(apply_patch({"~1": 1}, [op("replace", "/~01", 2)]), {"~1": 2})

    def test_invalid_tilde_escape_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": 1}, [op("replace", "/a~2", 1)])

    def test_trailing_tilde_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": 1}, [op("replace", "/a~", 1)])

    def test_empty_key_is_a_valid_member(self):
        self.assertEqual(apply_patch({"": 1}, [op("replace", "/", 2)]), {"": 2})


class AtomicityTests(unittest.TestCase):
    def test_failure_leaves_input_document_unmodified(self):
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchApplyError):
            apply_patch(doc, [op("add", "/a/-", 3), op("remove", "/missing", with_value=False)])
        self.assertEqual(doc, snapshot)

    def test_failure_returns_no_partial_result(self):
        with self.assertRaises(JsonPatchApplyError) as ctx:
            apply_patch({"a": 1}, [op("add", "/b", 2), op("test", "/a", 99)])
        self.assertEqual(ctx.exception.index, 1)

    def test_result_does_not_alias_input_values(self):
        value = {"x": [1]}
        result = apply_patch({}, [op("add", "/v", value)])
        value["x"].append(2)
        self.assertEqual(result, {"v": {"x": [1]}})

    def test_caller_mutation_of_patch_value_does_not_leak(self):
        value = {"x": 1}
        operation = PatchOperation("add", "/v", value)
        value["x"] = 2
        self.assertEqual(apply_patch({}, [operation]), {"v": {"x": 1}})


class RemoveReplaceTestTests(unittest.TestCase):
    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [op("remove", "/a", with_value=False)])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [op("replace", "/a", 1)])

    def test_replace_list_index_out_of_range_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1], [op("replace", "/1", 2)])

    def test_remove_list_index_out_of_range_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1], [op("remove", "/1", with_value=False)])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [op("remove", "", with_value=False)])

    def test_test_mismatch_raises_test_error(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [op("test", "/a", 2)])

    def test_test_missing_path_is_apply_error(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [op("test", "/a", 1)])

    def test_test_error_is_apply_error_and_json_patch_error(self):
        self.assertTrue(issubclass(JsonPatchTestError, JsonPatchApplyError))
        self.assertTrue(issubclass(JsonPatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))


class PathResolutionTests(unittest.TestCase):
    def test_missing_intermediate_member_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [op("add", "/a/b", 1)])

    def test_scalar_intermediate_fails(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [op("add", "/a/b", 1)])

    def test_dash_is_not_a_traversable_index(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": []}, [op("replace", "/a/-/x", 1)])

    def test_leading_zero_index_is_rejected(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1, 2], [op("replace", "/01", 3)])

    def test_non_numeric_list_index_is_rejected(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1], [op("replace", "/x", 3)])

    def test_negative_index_is_rejected(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1], [op("replace", "/-1", 3)])

    def test_huge_index_is_out_of_range_not_a_crash(self):
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1], [op("remove", "/" + "9" * 5000, with_value=False)])

    def test_path_without_leading_slash_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            parse_operations([op("add", "a", 1)])

    def test_non_string_path_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            parse_operations([op("add", 5, 1)])


class ValueEqualityTests(unittest.TestCase):
    def test_bool_does_not_equal_int(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": True}, [op("test", "/a", 1)])

    def test_int_equals_float_by_value(self):
        self.assertEqual(apply_patch({"a": 1}, [op("test", "/a", 1.0)]), {"a": 1})

    def test_object_key_order_ignored(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("test", "", {"b": 2, "a": 1})]), {"a": 1, "b": 2})

    def test_null_only_equals_null(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 0}, [op("test", "/a", None)])

    def test_json_equal_list_length_matters(self):
        self.assertFalse(json_equal([1], [1, 1]))

    def test_json_equal_string_vs_number(self):
        self.assertFalse(json_equal("1", 1))

    def test_json_equal_nested(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))


class ParseOperationsTests(unittest.TestCase):
    def test_returns_tuple_of_patch_operations(self):
        ops = parse_operations([op("add", "/a", 1), op("remove", "/a", with_value=False)])
        self.assertEqual(ops, (PatchOperation("add", "/a", 1), PatchOperation("remove", "/a")))
        self.assertIsInstance(ops, tuple)

    def test_empty_list_gives_empty_tuple(self):
        self.assertEqual(parse_operations([]), ())

    def test_patch_operation_is_frozen(self):
        operation = PatchOperation("add", "/a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            operation.path = "/b"  # type: ignore[misc]

    def test_operations_constant(self):
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_non_list_container_is_type_error(self):
        for bad in ("[]", b"[]", {"op": "add"}, None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_operations(bad)

    def test_non_list_container_in_apply_is_type_error(self):
        with self.assertRaises(TypeError):
            apply_patch({}, "add")
        with self.assertRaises(TypeError):
            apply_patch({}, None)


class MalformedRecordTests(unittest.TestCase):
    def assertInvalid(self, record):
        with self.assertRaises(JsonPatchValidationError):
            parse_operations([record])
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({}, [record])

    def test_record_must_be_mapping(self):
        for bad in ["add", ["add", "/a"], None, 1]:
            with self.subTest(bad=bad):
                self.assertInvalid(bad)

    def test_missing_op(self):
        self.assertInvalid({"path": "/a", "value": 1})

    def test_missing_path(self):
        self.assertInvalid({"op": "add", "value": 1})

    def test_missing_value_for_add(self):
        self.assertInvalid({"op": "add", "path": "/a"})

    def test_missing_value_for_test(self):
        self.assertInvalid({"op": "test", "path": "/a"})

    def test_unknown_operation(self):
        for bad in ["move", "copy", "ADD", "", None, 1, ["add"]]:
            with self.subTest(bad=bad):
                self.assertInvalid({"op": bad, "path": "/a", "value": 1})

    def test_unexpected_key(self):
        self.assertInvalid({"op": "add", "path": "/a", "value": 1, "from": "/b"})

    def test_remove_with_value_is_rejected(self):
        self.assertInvalid({"op": "remove", "path": "/a", "value": 1})

    def test_non_string_key_in_record(self):
        self.assertInvalid({"op": "add", "path": "/a", "value": 1, 3: 4})

    def test_non_string_path_types(self):
        for bad in [None, 1, ["/a"], b"/a"]:
            with self.subTest(bad=bad):
                self.assertInvalid({"op": "remove", "path": bad})

    def test_value_with_unsupported_type(self):
        for bad in [{1, 2}, (1, 2), object(), b"raw"]:
            with self.subTest(bad=bad):
                self.assertInvalid({"op": "add", "path": "/a", "value": bad})

    def test_value_with_non_string_object_key(self):
        self.assertInvalid({"op": "add", "path": "/a", "value": {1: "x"}})

    def test_non_finite_float_value(self):
        for bad in [math.nan, math.inf, -math.inf]:
            with self.subTest(bad=bad):
                self.assertInvalid({"op": "add", "path": "/a", "value": bad})

    def test_huge_int_value_is_accepted_without_overflow(self):
        big = 10**400
        self.assertEqual(apply_patch({}, [op("add", "/a", big)]), {"a": big})

    def test_huge_int_in_test_compares_without_overflow(self):
        big = 10**400
        self.assertEqual(apply_patch({"a": big}, [op("test", "/a", big)]), {"a": big})

    def test_document_with_unsupported_type_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": {1, 2}}, [])
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": float("nan")}, [])

    def test_document_non_string_key_is_rejected(self):
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({1: "a"}, [])

    def test_list_of_list_value_is_accepted(self):
        self.assertEqual(apply_patch([], [op("add", "/-", [[1]])]), [[[1]]])

    def test_too_deep_value_is_rejected_not_recursion_error(self):
        deep = []
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({}, [op("add", "/a", deep)])

    def test_self_referencing_value_is_rejected(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({}, [op("add", "/a", cyclic)])

    def test_patch_operation_rejects_bad_op(self):
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("move", "/a", 1)

    def test_patch_operation_rejects_non_string_path(self):
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", None, 1)

    def test_patch_operation_remove_with_value(self):
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("remove", "/a", 1)

    def test_error_reports_record_index(self):
        with self.assertRaises(JsonPatchValidationError) as ctx:
            parse_operations([op("add", "/a", 1), {"op": "bogus", "path": "/a"}])
        self.assertIn("record 1", str(ctx.exception))

    def test_malformed_record_later_in_list_fails_before_any_apply(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchValidationError):
            apply_patch(doc, [op("add", "/b", 2), {"op": "nope", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})


class ApplyErrorIndexTests(unittest.TestCase):
    def test_apply_error_reports_failing_index(self):
        with self.assertRaises(JsonPatchApplyError) as ctx:
            apply_patch({}, [op("add", "/a", 1), op("remove", "/zz", with_value=False)])
        self.assertEqual(ctx.exception.index, 1)

    def test_root_remove_error_reports_index(self):
        with self.assertRaises(JsonPatchApplyError) as ctx:
            apply_patch({}, [op("add", "/a", 1), op("remove", "", with_value=False)])
        self.assertEqual(ctx.exception.index, 1)


class DeterminismTests(unittest.TestCase):
    def test_same_input_gives_same_output(self):
        doc = {"b": [1, 2], "a": {"c": 3}}
        patch = [op("add", "/a/d", 4), op("replace", "/b/0", 0)]
        self.assertEqual(apply_patch(doc, patch), apply_patch(doc, patch))

    def test_repeated_application_does_not_mutate_inputs(self):
        doc = {"a": [1]}
        patch = [op("add", "/a/-", 2)]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(patch, [op("add", "/a/-", 2)])


if __name__ == "__main__":
    unittest.main()
