import copy
import dataclasses
import unittest

from repo_ready.d28f_json_patch_043 import (
    MAX_DEPTH,
    UNSET,
    JsonPatchError,
    JsonPatchTestError,
    PatchOperation,
    apply_patch,
    parse_operation,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/0"), ("a/b", "c~d", "0"))

    def test_escape_order_tilde_one_is_not_double_decoded(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_pointer_without_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(["/a"])  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_add_keeps_null_value(self) -> None:
        op = PatchOperation("add", "/a", None)
        self.assertIsNone(op.value)

    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, UNSET)

    def test_value_is_copied_on_construction(self) -> None:
        source = {"k": [1]}
        op = PatchOperation("add", "/a", source)
        source["k"].append(2)
        self.assertEqual(op.value, {"k": [1]})

    def test_is_frozen(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_missing_value_for_value_op_is_error(self) -> None:
        for name in ("add", "replace", "test"):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                PatchOperation(name, "/a")

    def test_value_for_remove_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_unsupported_operation_is_error(self) -> None:
        for name in ("move", "copy", "ADD", ""):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                PatchOperation(name, "/a", 1)

    def test_non_string_operation_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(["add"], "/a", 1)  # type: ignore[arg-type]

    def test_unhashable_operation_is_type_error_not_crash(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation({"op": "add"}, "/a", 1)  # type: ignore[arg-type]

    def test_non_string_path_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation("add", 3, 1)  # type: ignore[arg-type]

    def test_bad_pointer_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "no-slash", 1)

    def test_non_finite_float_value_is_error(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                PatchOperation("add", "/a", bad)

    def test_huge_int_value_is_accepted_without_overflow(self) -> None:
        big = 10 ** 400
        self.assertEqual(PatchOperation("add", "/a", big).value, big)

    def test_non_json_value_is_type_error(self) -> None:
        for bad in ({1, 2}, b"x", object(), (1, 2)):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                PatchOperation("add", "/a", bad)

    def test_non_string_object_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation("add", "/a", {1: "x"})

    def test_list_inside_value_holding_list_is_handled(self) -> None:
        op = PatchOperation("test", "/a", [[1], [2]])
        self.assertEqual(op.value, [[1], [2]])

    def test_too_deep_value_is_error_not_recursion_crash(self) -> None:
        deep: list = []
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", deep)

    def test_cyclic_value_is_error_not_recursion_crash(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", cyclic)


class TestParseOperation(unittest.TestCase):
    def test_parses_add(self) -> None:
        self.assertEqual(
            parse_operation({"op": "add", "path": "/a", "value": 1}),
            PatchOperation("add", "/a", 1),
        )

    def test_parses_remove_without_value(self) -> None:
        self.assertEqual(parse_operation({"op": "remove", "path": "/a"}).op, "remove")

    def test_unknown_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "remove", "path": "/a", "from": "/b"})

    def test_missing_member_is_error(self) -> None:
        for record in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(record=record), self.assertRaises(JsonPatchError):
                parse_operation(record)

    def test_non_mapping_is_type_error(self) -> None:
        for bad in (["add", "/a"], "add", None, 3):
            with self.subTest(record=bad), self.assertRaises(TypeError):
                parse_operation(bad)  # type: ignore[arg-type]

    def test_non_string_member_name_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_operation({1: "x", "op": "add", "path": "/a"})  # type: ignore[dict-item]

    def test_empty_mapping_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operation({})


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_valid_and_returns_tuple(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_mixes_records_and_operations_in_order(self) -> None:
        ops = parse_patch(
            [PatchOperation("remove", "/a"), {"op": "add", "path": "/b", "value": 2}]
        )
        self.assertEqual(ops, (PatchOperation("remove", "/a"), PatchOperation("add", "/b", 2)))

    def test_error_reports_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/b"}])
        self.assertEqual(ctx.exception.index, 1)

    def test_non_list_patch_is_type_error(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "abc", None):
            with self.subTest(patch=bad), self.assertRaises(TypeError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_non_record_item_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch([42])  # type: ignore[list-item]


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_add_array_element_inserts_at_index(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_dash_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_at_length_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_nested(self) -> None:
        result = apply_patch({"a": {"b": []}}, [{"op": "add", "path": "/a/b/-", "value": {"c": None}}])
        self.assertEqual(result, {"a": {"b": [{"c": None}]}})

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member_and_array_element(self) -> None:
        result = apply_patch(
            {"a": [1, 2]},
            [{"op": "replace", "path": "/a/0", "value": "x"}, {"op": "replace", "path": "/a", "value": None}],
        )
        self.assertEqual(result, {"a": None})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "s"}]), "s")

    def test_test_passes_when_equal(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1", "value": {"b": "x"}}]), doc)

    def test_test_on_root(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": 1},
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/a"},
                {"op": "replace", "path": "/b", "value": 3},
            ],
        )
        self.assertEqual(result, {"b": 3})

    def test_key_order_is_insertion_order(self) -> None:
        result = apply_patch({"b": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(list(result), ["b", "a"])

    def test_accepts_patch_operation_instances(self) -> None:
        self.assertEqual(apply_patch([], [PatchOperation("add", "/-", 1)]), [1])

    def test_accepts_tuple_patch(self) -> None:
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1})

    def test_escaped_keys_address_literal_names(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_patched_result_does_not_alias_value(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        value["k"].append(2)
        self.assertEqual(result, {"a": {"k": [1]}})

    def test_null_and_boolean_values_are_preserved(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/n", "value": None}, {"op": "add", "path": "/t", "value": True}])
        self.assertEqual(result, {"n": None, "t": True})


class TestApplyPatchEdgeCases(unittest.TestCase):
    def test_zero_is_not_equal_to_false(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_one_is_not_equal_to_true(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_numeric_equality_across_int_and_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_compares_object_keys_exactly(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": None}}])

    def test_test_compares_list_length(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])

    def test_test_against_string_and_null(self) -> None:
        apply_patch({"a": None, "s": "x"}, [{"op": "test", "path": "/a", "value": None}, {"op": "test", "path": "/s", "value": "x"}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"s": "1"}, [{"op": "test", "path": "/s", "value": 1}])

    def test_huge_integers_compare_exactly(self) -> None:
        big = 10 ** 400
        result = apply_patch({"a": big}, [{"op": "test", "path": "/a", "value": big}])
        self.assertEqual(result, {"a": big})
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": big}, [{"op": "test", "path": "/a", "value": big + 1}])

    def test_empty_string_key_is_valid_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_leading_zero_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_remove_from_empty_array_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])

    def test_dash_is_not_valid_for_remove_or_replace(self) -> None:
        for op in ({"op": "remove", "path": "/-"}, {"op": "replace", "path": "/-", "value": 1}):
            with self.subTest(op=op["op"]), self.assertRaises(JsonPatchError):
                apply_patch([1], [op])

    def test_removing_whole_document_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/" + "9" * 400, "value": 1}])

    def test_index_bounds_for_replace_and_test(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/1", "value": 2}])

    def test_add_beyond_length_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_deterministic_repeated_application(self) -> None:
        doc = {"z": 1, "a": [1, 2]}
        patch = [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/z"}]
        self.assertEqual(apply_patch(doc, patch), apply_patch(doc, patch))

    def test_scalar_document_accepts_root_operations(self) -> None:
        self.assertIsNone(apply_patch("x", [{"op": "replace", "path": "", "value": None}]))


class TestApplyPatchAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back_all_changes(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchTestError) as ctx:
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "test", "path": "/a", "value": 9}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_invalid_later_record_rejected_before_any_op_runs(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_returned_document_is_independent_of_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})


class TestApplyPatchInvalidInput(unittest.TestCase):
    def test_non_list_patch_is_type_error(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "remove", None, 1):
            with self.subTest(patch=bad), self.assertRaises(TypeError):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_non_json_document_is_type_error(self) -> None:
        for bad in ({1, 2}, object(), (1,)):
            with self.subTest(doc=bad), self.assertRaises(TypeError):
                apply_patch(bad, [])  # type: ignore[arg-type]

    def test_document_with_non_string_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({1: "a"}, [])  # type: ignore[dict-item]

    def test_document_with_nan_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("nan")}, [])

    def test_document_too_deep_is_error(self) -> None:
        deep: list = []
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            apply_patch(deep, [])

    def test_unknown_operation_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a", "from": "/b"}])

    def test_op_and_path_type_errors_in_records(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": ["add"], "path": "/a", "value": 1}])
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": "add", "path": None, "value": 1}])

    def test_traversal_through_scalar_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_intermediate_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_test_missing_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_non_numeric_index_is_error(self) -> None:
        for bad in ("a", "-1", "1.0", " 1"):
            with self.subTest(index=bad), self.assertRaises(JsonPatchError):
                apply_patch([1], [{"op": "test", "path": "/" + bad, "value": 1}])

    def test_value_with_set_is_type_error_before_applying(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": {1}}])

    def test_error_index_is_none_for_standalone_parse_errors(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_operation({"op": "nope", "path": "/a"})
        self.assertIsNone(ctx.exception.index)

    def test_error_types_are_value_errors(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))
        self.assertTrue(issubclass(JsonPatchTestError, JsonPatchError))


if __name__ == "__main__":
    unittest.main()
