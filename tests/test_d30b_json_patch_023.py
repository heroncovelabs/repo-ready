import dataclasses
import unittest

from repo_ready.d30b_json_patch_023 import (
    MAX_DEPTH,
    OPERATIONS,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestAddRemoveReplaceTest(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_insert_at_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_test_matching_value_is_noop(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2]}]), doc)

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "x"},
            {"op": "replace", "path": "/list/0", "value": "y"},
            {"op": "test", "path": "/list", "value": ["y"]},
            {"op": "remove", "path": "/list/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": []})

    def test_nested_path(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a/b/0/c", "value": 2}]),
            {"a": {"b": [{"c": 2}]}},
        )


class TestPointerEscapes(unittest.TestCase):
    def test_tilde1_is_slash(self) -> None:
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "replace", "path": "/a~1b", "value": 2}]), {"a/b": 2})

    def test_tilde0_is_tilde(self) -> None:
        self.assertEqual(apply_patch({"~": 1}, [{"op": "replace", "path": "/~0", "value": 2}]), {"~": 2})

    def test_escape_order_tilde1_is_not_double_decoded(self) -> None:
        # "~01" decodes to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_key_is_addressable(self) -> None:
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_parse_pointer_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_parse_pointer_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))


class TestAtomicRollback(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a", "value": [0]},
        ]
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_reports_operation_index(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertIsInstance(ctx.exception, JsonPatchError)

    def test_result_is_independent_of_input_values(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        value["k"].append(2)
        self.assertEqual(result, {"v": {"k": [1]}})

    def test_input_patch_value_not_aliased_in_result(self) -> None:
        value = [1]
        result = apply_patch([], [{"op": "add", "path": "/-", "value": value}])
        result[0].append(9)
        self.assertEqual(value, [1])


class TestApplicationErrors(unittest.TestCase):
    def assertApplyError(self, doc, op) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, [op])

    def test_test_mismatch(self) -> None:
        self.assertApplyError({"a": 1}, {"op": "test", "path": "/a", "value": 2})

    def test_test_missing_path(self) -> None:
        self.assertApplyError({}, {"op": "test", "path": "/a", "value": 1})

    def test_remove_missing_object_member(self) -> None:
        self.assertApplyError({}, {"op": "remove", "path": "/a"})

    def test_replace_missing_object_member(self) -> None:
        self.assertApplyError({}, {"op": "replace", "path": "/a", "value": 1})

    def test_remove_whole_document(self) -> None:
        self.assertApplyError({"a": 1}, {"op": "remove", "path": ""})

    def test_remove_array_index_out_of_range(self) -> None:
        self.assertApplyError([1], {"op": "remove", "path": "/1"})

    def test_replace_array_index_out_of_range(self) -> None:
        self.assertApplyError([1], {"op": "replace", "path": "/1", "value": 0})

    def test_add_array_index_past_end(self) -> None:
        self.assertApplyError([1], {"op": "add", "path": "/2", "value": 0})

    def test_add_array_dash_is_not_an_index_for_remove(self) -> None:
        self.assertApplyError([1], {"op": "remove", "path": "/-"})

    def test_add_missing_parent(self) -> None:
        self.assertApplyError({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_traverse_scalar(self) -> None:
        self.assertApplyError({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_leading_zero_index_rejected(self) -> None:
        self.assertApplyError([1, 2], {"op": "replace", "path": "/01", "value": 0})

    def test_non_numeric_index_rejected(self) -> None:
        self.assertApplyError([1], {"op": "replace", "path": "/x", "value": 0})

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        self.assertApplyError([1], {"op": "remove", "path": "/" + "9" * 400})

    def test_negative_index_rejected(self) -> None:
        self.assertApplyError([1], {"op": "remove", "path": "/-1"})


class TestValidation(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for bad in ({"op": "add"}, "abc", None, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                apply_patch({}, bad)

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1})

    def test_record_must_be_mapping(self) -> None:
        for bad in (["add", "/a", 1], "add", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                apply_patch({}, [bad])

    def test_missing_op(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_unknown_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=op), self.assertRaises((JsonPatchError, TypeError)):
                apply_patch({}, [{"op": op, "path": "", "value": 1}])

    def test_missing_value_for_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch({}, [{"op": op, "path": ""}])

    def test_null_value_is_a_real_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_value_forbidden_on_remove(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, 3: 4}])

    def test_path_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": "add", "path": ["a"], "value": 1}])

    def test_op_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": ["add"], "path": "", "value": 1}])

    def test_pointer_without_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_pointer_bad_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_pointer_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)

    def test_pattern_match_does_not_accept_trailing_newline(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "remove", "path": "/1\n"}])

    def test_nan_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": float("nan")}])

    def test_infinite_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": float("inf")}])

    def test_huge_int_value_accepted_without_overflow(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": big}]), {"a": big})

    def test_tuple_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": (1, 2)}])

    def test_set_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {1}}])

    def test_list_value_containing_list_is_fine_for_test(self) -> None:
        self.assertEqual(apply_patch([[1]], [{"op": "test", "path": "/0", "value": [1]}]), [[1]])

    def test_non_string_object_key_in_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {1: 2}}])

    def test_non_json_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": object()}, [])

    def test_document_with_nan_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("nan")}, [])

    def test_excessive_depth_rejected(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": value}])

    def test_error_names_failing_record(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "add", "path": "", "value": 1}, {"op": "bogus", "path": ""}])
        self.assertIn("patch[1]", str(ctx.exception))


class TestPatchOperation(unittest.TestCase):
    def test_valid_construction(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual(op.to_dict(), {"op": "add", "path": "/a", "value": 1})

    def test_remove_has_no_value_key(self) -> None:
        self.assertEqual(PatchOperation("remove", "/a").to_dict(), {"op": "remove", "path": "/a"})

    def test_frozen(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_value_required_at_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("replace", "/a")

    def test_value_rejected_for_remove_at_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_bad_path_at_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "a")

    def test_op_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(["add"], "", 1)  # type: ignore[arg-type]

    def test_path_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation("remove", None)  # type: ignore[arg-type]

    def test_operation_objects_accepted_in_patch(self) -> None:
        ops = parse_patch([PatchOperation("add", "/a", 1)])
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_parse_patch_returns_tuple_in_order(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(tuple(o.op for o in ops), ("remove", "add"))
        self.assertIsInstance(ops, tuple)

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_int(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_equals_float(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 1.5))

    def test_huge_int_vs_float_no_overflow(self) -> None:
        self.assertFalse(json_equal(10**400, 1.0))
        self.assertTrue(json_equal(10**400, 10**400))

    def test_null_and_strings(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("1", 1))
        self.assertTrue(json_equal("a", "a"))

    def test_array_order_matters(self) -> None:
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal([1], [1, 1]))

    def test_object_key_order_does_not_matter(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 1}))

    def test_nested_bool_mismatch(self) -> None:
        self.assertFalse(json_equal({"a": [True]}, {"a": [1]}))

    def test_list_and_dict_differ(self) -> None:
        self.assertFalse(json_equal([], {}))


if __name__ == "__main__":
    unittest.main()
