import copy
import unittest

from repo_ready.d30a_json_patch_123 import (
    MAX_DEPTH,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    parse_patch,
    validate_json,
)


class TestAddRemoveReplaceTest(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_middle(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_array_index_equal_to_length(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_test_success_returns_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": "c"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), {"a": [1, {"b": "c"}]})

    def test_test_failure_raises(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_path_raises(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/l/-", "value": 1},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "remove", "path": "/l/0"},
        ]
        self.assertEqual(apply_patch({"l": []}, patch), {"l": [2]})

    def test_nested_pointer_path(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/b/0/c", "value": 2}]), {"a": {"b": [{"c": 2}]}})


class TestPointerEscapes(unittest.TestCase):
    def test_tilde1_unescapes_to_slash(self) -> None:
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "replace", "path": "/a~1b", "value": 2}]), {"a/b": 2})

    def test_tilde0_unescapes_to_tilde(self) -> None:
        self.assertEqual(apply_patch({"m~n": 1}, [{"op": "replace", "path": "/m~0n", "value": 2}]), {"m~n": 2})

    def test_escape_order_tilde1_is_not_double_decoded(self) -> None:
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(apply_patch({"~1": 1}, [{"op": "replace", "path": "/~01", "value": 2}]), {"~1": 2})

    def test_empty_key_token(self) -> None:
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_invalid_escape_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a~2b"}])

    def test_trailing_tilde_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a~"}])


class TestAtomicRollback(unittest.TestCase):
    def test_failure_in_middle_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_later_record_applies_nothing(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "bogus", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})

    def test_result_does_not_alias_input(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_error_message_names_operation_index(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertIn("operation 1", str(ctx.exception))


class TestApplicationErrors(unittest.TestCase):
    def test_missing_parent(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_member(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_array_index_out_of_range_for_add(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_array_index_out_of_range_for_remove(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 1}])

    def test_dash_is_invalid_outside_add(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_addressing_inside_scalar(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_all_application_errors_are_json_patch_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])


class TestStrictRecordValidation(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "add"}, ("x",), None, "abc"):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_record_must_be_mapping(self) -> None:
        for bad in (["add", "/a"], "add", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_record_with_non_string_member_name(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_missing_op_or_path(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove"}])

    def test_op_must_be_known_string(self) -> None:
        for bad in ("move", "copy", "ADD", None, 1, ["add"]):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": bad, "path": "/a", "value": 1}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_value_none_is_a_real_value(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": None}])
        self.assertIsNone(ops[0].value)
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_missing_value_sentinel_is_not_null(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        self.assertIsNone(PatchOperation("add", "/a", None).value)
        self.assertIsNot(PatchOperation("remove", "/a").value, None)

    def test_remove_rejects_value_member(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_unknown_members_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_path_must_be_string(self) -> None:
        for bad in (None, 0, ["a"], b"/a"):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "remove", "path": bad}])

    def test_path_must_start_with_slash(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "a"}])

    def test_record_after_valid_ones_still_validated(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove", "path": 5}])

    def test_patch_operation_instances_accepted(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual(apply_patch({}, [op]), {"a": 1})

    def test_patch_operation_validates_itself(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("replace", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("nope", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", 3)

    def test_patch_operation_is_frozen(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]

    def test_parse_patch_is_deterministic_tuple(self) -> None:
        raw = [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": 1}]
        self.assertEqual(parse_patch(raw), parse_patch(raw))
        self.assertIsInstance(parse_patch(raw), tuple)
        self.assertEqual(parse_patch([]), ())


class TestValueValidation(unittest.TestCase):
    def test_document_must_be_json(self) -> None:
        for bad in ({1, 2}, (1,), b"x", object(), 1 + 2j):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                apply_patch(bad, [])

    def test_patch_value_must_be_json(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {1, 2}}])

    def test_nested_non_json_value_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": [[object()]]}])

    def test_non_string_object_key_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {1: "x"}}])
        with self.assertRaises(InvalidPatchError):
            apply_patch({1: "x"}, [])

    def test_list_containing_list_is_accepted(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": [[1], {"k": [2]}]}]), {"a": [[1], {"k": [2]}]})

    def test_non_finite_floats_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                validate_json(bad)
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [{"op": "add", "path": "/a", "value": bad}])

    def test_huge_integer_is_valid_json_and_does_not_overflow(self) -> None:
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": big}]), {"a": big})
        self.assertEqual(apply_patch({"a": big}, [{"op": "test", "path": "/a", "value": big}]), {"a": big})

    def test_huge_integer_as_document(self) -> None:
        self.assertEqual(apply_patch(10 ** 400, []), 10 ** 400)

    def test_large_finite_float_accepted(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1e308}]), {"a": 1e308})

    def test_reference_cycle_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            validate_json(cyclic)
        d: dict = {}
        d["self"] = d
        with self.assertRaises(InvalidPatchError):
            apply_patch(d, [])

    def test_depth_limit(self) -> None:
        nested: list = []
        for _ in range(MAX_DEPTH - 2):
            nested = [nested]
        validate_json(nested)
        too_deep: list = []
        for _ in range(MAX_DEPTH + 5):
            too_deep = [too_deep]
        with self.assertRaises(InvalidPatchError):
            validate_json(too_deep)

    def test_bool_is_not_confused_with_int_in_test(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_compares_objects_by_key_set(self) -> None:
        self.assertEqual(apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}]), {"a": {"x": 1, "y": 2}})
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_test_compares_arrays_by_length_and_order(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [2, 1]}])
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])


if __name__ == "__main__":
    unittest.main()
