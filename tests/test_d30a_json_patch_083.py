import copy
import dataclasses
import unittest

from repo_ready.d30a_json_patch_083 import (
    OPERATIONS,
    JsonPatchError,
    JsonPatchOperationError,
    JsonPatchTestFailed,
    JsonPatchValidationError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ("a/b", "m~n", ""))

    def test_tilde_escape_order(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_pointer(None)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchValidationError):
            parse_pointer(["/a"])  # type: ignore[arg-type]

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_pointer("a/b")

    def test_rejects_bad_tilde_escape(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_pointer("/a~2")
        with self.assertRaises(JsonPatchValidationError):
            parse_pointer("/a~")


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertEqual((op.op, op.path), ("remove", "/a"))

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a")

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("remove", "/a", 1)

    def test_null_value_is_a_value(self) -> None:
        self.assertIsNone(PatchOperation("replace", "/a", None).value)

    def test_unsupported_ops_are_named(self) -> None:
        for name in ("move", "copy"):
            with self.subTest(op=name):
                with self.assertRaisesRegex(JsonPatchValidationError, "unsupported"):
                    PatchOperation(name, "/a", 1)

    def test_unknown_op(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("increment", "/a", 1)

    def test_op_must_be_str_not_unhashable(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation(["add"], "/a", 1)  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", 3, 1)  # type: ignore[arg-type]

    def test_value_rejects_non_json(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", (1, 2))
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", {1, 2})
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", b"x")

    def test_value_rejects_non_finite_float(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", float("nan"))
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", float("inf"))

    def test_value_accepts_huge_int(self) -> None:
        big = 10**400
        self.assertEqual(PatchOperation("add", "/a", big).value, big)

    def test_value_rejects_non_str_key(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            PatchOperation("add", "/a", {1: "x"})

    def test_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_tuple_patch_accepted(self) -> None:
        ops = parse_patch(({"op": "remove", "path": "/a"},))
        self.assertEqual(ops, (PatchOperation("remove", "/a"),))

    def test_rejects_non_sequence_patch(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "remove", None, 3):
            with self.subTest(patch=bad):
                with self.assertRaises(JsonPatchValidationError):
                    parse_patch(bad)

    def test_rejects_non_mapping_record_with_index(self) -> None:
        with self.assertRaises(JsonPatchValidationError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, ["remove"]])
        self.assertEqual(ctx.exception.index, 1)

    def test_rejects_non_str_member_name(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_rejects_missing_op_or_path(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchValidationError):
            parse_patch([{"op": "add", "value": 1}])

    def test_rejects_unknown_member(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_rejects_missing_value_for_add(self) -> None:
        with self.assertRaises(JsonPatchValidationError) as ctx:
            parse_patch([{"op": "add", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 0)

    def test_rejects_unhashable_op_in_mapping(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])

    def test_accepts_operation_objects(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual(parse_patch([op]), (op,))


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_middle(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_array_end_with_dash_and_index_len(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError) as ctx:
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]),
                         {"a": None})

    def test_add_into_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_added_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]),
                         {"a": 2})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]),
                         [5, 2])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_past_end_fails(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")


class TestApplyTest(unittest.TestCase):
    def test_test_passes_and_leaves_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc
        )

    def test_test_mismatch_raises_test_failed(self) -> None:
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertIsInstance(ctx.exception, JsonPatchOperationError)
        self.assertEqual(ctx.exception.index, 0)

    def test_test_missing_path_fails_as_operation_error(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_bool_is_not_int(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_int_equals_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_null_and_string(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": ""}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_compares_nested_structures_strictly(self) -> None:
        apply_patch({"a": [1, {"k": True}]},
                    [{"op": "test", "path": "/a", "value": [1, {"k": True}]}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": [1, {"k": 1}]},
                        [{"op": "test", "path": "/a", "value": [1, {"k": True}]}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": {"k": 1}}, [{"op": "test", "path": "/a", "value": {"j": 1}}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])

    def test_test_root(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": []}])

    def test_test_dict_vs_list_mismatch(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": []}, [{"op": "test", "path": "/a", "value": {}}])


class TestAtomicity(unittest.TestCase):
    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": 1}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "replace", "path": "/c", "value": 9},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchOperationError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_patch_records_not_mutated(self) -> None:
        record = {"op": "add", "path": "/a", "value": {"x": 1}}
        apply_patch({}, [record])
        result = apply_patch({}, [record])
        result["a"]["x"] = 2
        self.assertEqual(record, {"op": "add", "path": "/a", "value": {"x": 1}})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})


class TestOrdering(unittest.TestCase):
    def test_operations_apply_in_order(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b", "value": [0]},
            {"op": "add", "path": "/b/-", "value": 1},
            {"op": "remove", "path": "/b/0"},
        ])
        self.assertEqual(result, {"a": 2, "b": [1]})
        self.assertEqual(list(result), ["a", "b"])

    def test_same_patch_same_result(self) -> None:
        patch = [{"op": "add", "path": "/x", "value": {"k": [1, 2]}}]
        self.assertEqual(apply_patch({}, patch), apply_patch({}, patch))


class TestInvalidInputs(unittest.TestCase):
    def test_document_rejects_tuple(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch(([1],), [])

    def test_document_rejects_non_str_key(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({1: "a"}, [])

    def test_document_rejects_nan(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": float("nan")}, [])

    def test_document_rejects_set_and_object(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": {1}}, [])
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": object()}, [])

    def test_document_rejects_cycle(self) -> None:
        doc: dict = {}
        doc["self"] = doc
        with self.assertRaises(JsonPatchValidationError):
            apply_patch(doc, [])

    def test_patch_rejects_non_list(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({}, {"op": "remove", "path": "/a"})  # type: ignore[arg-type]

    def test_patch_record_rejects_non_mapping(self) -> None:
        with self.assertRaises(JsonPatchValidationError) as ctx:
            apply_patch({}, ["add"])
        self.assertEqual(ctx.exception.index, 0)

    def test_unsupported_move_and_copy(self) -> None:
        for name in ("move", "copy"):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchValidationError):
                    apply_patch({"a": 1}, [{"op": name, "path": "/b", "from": "/a"}])

    def test_bad_pointer_in_record(self) -> None:
        with self.assertRaises(JsonPatchValidationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_bad_value_in_record_reports_index(self) -> None:
        with self.assertRaises(JsonPatchValidationError) as ctx:
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "add", "path": "/b", "value": float("inf")},
            ])
        self.assertEqual(ctx.exception.index, 1)

    def test_index_leading_zero_and_non_digits_rejected(self) -> None:
        for token in ("01", "-1", "x", "1.0", " 1"):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchOperationError):
                    apply_patch([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        with self.assertRaises(JsonPatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/" + "9" * 5000}])

    def test_scalar_root_document(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)
        with self.assertRaises(JsonPatchOperationError):
            apply_patch(5, [{"op": "add", "path": "/a", "value": 1}])

    def test_large_int_in_document_is_kept(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({"n": big}, []), {"n": big})

    def test_all_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(JsonPatchValidationError, ValueError))
        self.assertTrue(issubclass(JsonPatchOperationError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchTestFailed, JsonPatchOperationError))


if __name__ == "__main__":
    unittest.main()
