import copy
import math
import unittest

from repo_ready.d29a_json_patch_083 import (
    MAX_DEPTH,
    UNSET,
    JsonPatchError,
    Operation,
    PatchApplyError,
    PatchValidationError,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestApplyHappyPath(unittest.TestCase):
    def test_add_object_member(self) -> None:
        doc = {"a": 1}
        out = apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(out, {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        out = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}])
        self.assertEqual(out, {"a": 9})

    def test_add_array_insert_at_index(self) -> None:
        out = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2, 3])

    def test_add_array_append_with_dash(self) -> None:
        out = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_array_at_length_is_allowed(self) -> None:
        out = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_member_and_element(self) -> None:
        out = apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": "x"}])
        self.assertEqual(out, {"a": ["x", 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]), None)

    def test_test_passes_and_leaves_doc_unchanged(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        out = apply_patch(doc, [{"op": "test", "path": "/a/b", "value": [1, 2]}])
        self.assertEqual(out, doc)

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_sequential_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "a"},
            {"op": "add", "path": "/list/-", "value": "b"},
            {"op": "remove", "path": "/list/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": ["b"]})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)

    def test_empty_document_and_empty_containers(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": {}}]), {"k": {}})
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": []}]), [[]])

    def test_tuple_patch_accepted(self) -> None:
        out = apply_patch({}, ({"op": "add", "path": "/a", "value": 1},))
        self.assertEqual(out, {"a": 1})

    def test_input_document_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3},
                          {"op": "add", "path": "/a/-", "value": 4}])
        self.assertEqual(doc, snapshot)

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_escaped_tokens(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        out = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 10},
                                {"op": "replace", "path": "/m~0n", "value": 20}])
        self.assertEqual(out, {"a/b": 10, "m~n": 20})

    def test_key_named_with_tilde1_is_not_slash(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(apply_patch({"~1": 1}, [{"op": "remove", "path": "/~01"}]), {})

    def test_null_and_falsy_values_are_real_values(self) -> None:
        for value in (None, False, 0, "", [], {}):
            out = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
            self.assertEqual(out, {"k": value})

    def test_test_distinguishes_bool_from_int(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_large_integers_are_supported(self) -> None:
        big = 10 ** 400
        out = apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": big}])
        self.assertEqual(out, {"a": big})
        out = apply_patch({"a": big}, [{"op": "test", "path": "/a", "value": big}])
        self.assertEqual(out, {"a": big})


class TestRollback(unittest.TestCase):
    def test_failure_in_middle_leaves_input_untouched_and_raises(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])

    def test_no_partial_result_is_returned(self) -> None:
        doc = {"a": 1}
        try:
            result = apply_patch(doc, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/nope"},
            ])
        except PatchApplyError:
            result = None
        self.assertIsNone(result)
        self.assertEqual(doc, {"a": 1})


class TestApplyErrors(unittest.TestCase):
    def assertApplyFails(self, doc, op: dict) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, [op])

    def test_remove_missing_object_member(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "remove", "path": "/b"})

    def test_replace_missing_object_member(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "replace", "path": "/b", "value": 1})

    def test_missing_intermediate_parent(self) -> None:
        self.assertApplyFails({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_array_index_out_of_range_for_add(self) -> None:
        self.assertApplyFails([1], {"op": "add", "path": "/2", "value": 1})

    def test_array_index_out_of_range_for_remove(self) -> None:
        self.assertApplyFails([1], {"op": "remove", "path": "/1"})

    def test_array_index_out_of_range_for_replace(self) -> None:
        self.assertApplyFails([1], {"op": "replace", "path": "/1", "value": 1})

    def test_array_index_not_numeric(self) -> None:
        self.assertApplyFails([1], {"op": "replace", "path": "/x", "value": 1})

    def test_array_index_leading_zero_rejected(self) -> None:
        self.assertApplyFails([1, 2], {"op": "remove", "path": "/01"})

    def test_array_index_negative_rejected(self) -> None:
        self.assertApplyFails([1, 2], {"op": "remove", "path": "/-1"})

    def test_array_index_non_ascii_digit_rejected(self) -> None:
        self.assertApplyFails([1, 2], {"op": "remove", "path": "/\u0661"})

    def test_dash_rejected_for_remove(self) -> None:
        self.assertApplyFails([1], {"op": "remove", "path": "/-"})

    def test_dash_rejected_for_replace(self) -> None:
        self.assertApplyFails([1], {"op": "replace", "path": "/-", "value": 1})

    def test_dash_rejected_for_test_traversal(self) -> None:
        self.assertApplyFails([[1]], {"op": "test", "path": "/-", "value": 1})

    def test_descend_into_scalar(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_remove_root_rejected(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "remove", "path": ""})

    def test_test_failure_on_member(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "test", "path": "/a", "value": 2})

    def test_test_missing_member(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "test", "path": "/b", "value": 1})

    def test_test_failure_at_root(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "test", "path": "", "value": {}})

    def test_test_nested_list_mismatch(self) -> None:
        self.assertApplyFails({"a": [1, [2]]}, {"op": "test", "path": "/a", "value": [1, [3]]})

    def test_test_list_length_mismatch(self) -> None:
        self.assertApplyFails({"a": [1]}, {"op": "test", "path": "/a", "value": [1, 2]})

    def test_test_dict_key_mismatch(self) -> None:
        self.assertApplyFails({"a": {"x": 1}}, {"op": "test", "path": "/a", "value": {"y": 1}})

    def test_test_none_vs_false(self) -> None:
        self.assertApplyFails({"a": None}, {"op": "test", "path": "/a", "value": False})

    def test_test_string_vs_number(self) -> None:
        self.assertApplyFails({"a": "1"}, {"op": "test", "path": "/a", "value": 1})


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_missing_leading_slash(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("a/b")

    def test_invalid_escape_tilde_two(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("/a~")

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestJsonEqual(unittest.TestCase):
    def test_equal_structures(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]}))

    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(1, True))

    def test_none_is_not_false_or_empty(self) -> None:
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal(None, ""))
        self.assertFalse(json_equal(None, []))

    def test_string_is_not_list(self) -> None:
        self.assertFalse(json_equal("ab", ["a", "b"]))

    def test_list_is_not_dict(self) -> None:
        self.assertFalse(json_equal([], {}))

    def test_dict_key_sets_differ(self) -> None:
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))


class TestOperationDataclass(unittest.TestCase):
    def test_valid_operations(self) -> None:
        self.assertEqual(Operation("add", "/a", 1).value, 1)
        self.assertIs(Operation("remove", "/a").value, UNSET)

    def test_frozen(self) -> None:
        op = Operation("remove", "/a")
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation("move", "/a")  # type: ignore[arg-type]

    def test_non_string_op_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation(["add"], "/a", 1)  # type: ignore[arg-type]

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation("remove", ["/a"])  # type: ignore[arg-type]

    def test_add_without_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation("add", "/a")

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation("remove", "/a", 1)

    def test_value_must_be_json(self) -> None:
        with self.assertRaises(PatchValidationError):
            Operation("add", "/a", (1, 2))


class TestParsePatchValidation(unittest.TestCase):
    def test_parse_returns_operations(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "test", "path": "", "value": 1}])
        self.assertEqual(ops, (Operation("remove", "/a"), Operation("test", "", 1)))

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch({"op": "remove", "path": "/a"})  # type: ignore[arg-type]

    def test_patch_must_not_be_string(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch("[]")  # type: ignore[arg-type]

    def test_patch_none_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch(None)  # type: ignore[arg-type]

    def test_record_must_be_object(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([["add", "/a", 1]])

    def test_record_missing_op(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"path": "/a", "value": 1}])

    def test_record_missing_path(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove"}])

    def test_unknown_op_name(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "move", "path": "/a", "from": "/b"}])

    def test_op_must_be_string_not_list(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])

    def test_op_must_be_string_not_dict(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": {"x": 1}, "path": "/a", "value": 1}])

    def test_path_must_be_string(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": ["/a"]}])

    def test_path_bad_pointer(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "a"}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a"}])

    def test_test_requires_value_even_when_null(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "test", "path": "/a"}])

    def test_remove_rejects_value_member(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])

    def test_unknown_member_rejected_even_when_irrelevant(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", "comment": "x"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", 1: "x"}])

    def test_non_json_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": {1, 2}}])

    def test_nan_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": math.nan}])

    def test_infinite_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": math.inf}])

    def test_error_names_failing_record_index(self) -> None:
        with self.assertRaisesRegex(PatchValidationError, r"patch\[1\]"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])

    def test_validation_error_is_json_patch_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "bogus", "path": "/a"}])

    def test_invalid_patch_does_not_touch_document(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchValidationError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "x", "path": ""}])
        self.assertEqual(doc, {"a": 1})


class TestDocumentValidation(unittest.TestCase):
    def test_document_tuple_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch((1, 2), [])

    def test_document_set_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({1, 2}, [])

    def test_document_non_str_key_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({1: "a"}, [])

    def test_document_nan_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({"a": math.nan}, [])

    def test_document_nested_list_with_bad_item_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({"a": [[object()]]}, [])

    def test_document_bytes_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({"a": b"x"}, [])

    def test_validate_json_value_accepts_scalars(self) -> None:
        for value in (None, True, 0, -5, 1.5, "s", [], {}):
            validate_json_value(value)

    def test_validate_json_value_depth_limit(self) -> None:
        deep: list = []
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(PatchValidationError):
            validate_json_value(deep)

    def test_huge_int_is_not_converted_to_float(self) -> None:
        huge = 10 ** 400
        validate_json_value(huge)
        self.assertFalse(json_equal(huge, float("inf")))


if __name__ == "__main__":
    unittest.main()
