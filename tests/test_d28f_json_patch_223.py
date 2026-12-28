import unittest

from repo_ready.d28f_json_patch_223 import (
    MISSING,
    OPERATIONS,
    PatchApplyError,
    PatchError,
    PatchOperation,
    PatchValidationError,
    apply_patch,
    parse_operation,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty_tuple(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_splits_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_tilde_and_slash_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(path=bad), self.assertRaises(PatchValidationError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, ["/a"]):
            with self.subTest(path=bad), self.assertRaises(PatchValidationError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, MISSING)

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("remove", "/a", 1)

    def test_add_replace_test_require_value(self) -> None:
        for name in ("add", "replace", "test"):
            with self.subTest(op=name), self.assertRaises(PatchValidationError):
                PatchOperation(name, "/a")

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=bad), self.assertRaises(PatchValidationError):
                PatchOperation(bad, "/a", 1)  # type: ignore[arg-type]

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("add", "no-slash", 1)

    def test_none_is_a_valid_value(self) -> None:
        self.assertIsNone(PatchOperation("add", "/a", None).value)

    def test_non_json_values_rejected(self) -> None:
        bad_values = [
            (1, 2),
            {1: "x"},
            {"a": {"b": object()}},
            [set()],
            float("nan"),
            float("inf"),
            b"raw",
        ]
        for value in bad_values:
            with self.subTest(value=value), self.assertRaises(PatchValidationError):
                PatchOperation("add", "/a", value)

    def test_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(Exception):
            op.path = "/b"  # type: ignore[misc]


class TestParseOperation(unittest.TestCase):
    def test_parses_add(self) -> None:
        self.assertEqual(
            parse_operation({"op": "add", "path": "/a", "value": 1}),
            PatchOperation("add", "/a", 1),
        )

    def test_parses_remove_without_value(self) -> None:
        self.assertEqual(
            parse_operation({"op": "remove", "path": "/a"}),
            PatchOperation("remove", "/a"),
        )

    def test_rejects_non_mapping(self) -> None:
        for bad in ([("op", "add")], "add", None, 3):
            with self.subTest(record=bad), self.assertRaises(PatchValidationError):
                parse_operation(bad)

    def test_rejects_missing_keys(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(record=bad), self.assertRaises(PatchValidationError):
                parse_operation(bad)

    def test_rejects_unknown_keys_deterministically(self) -> None:
        with self.assertRaises(PatchValidationError) as ctx:
            parse_operation({"op": "add", "path": "/a", "value": 1, "from": "/b", "x": 2})
        self.assertEqual(str(ctx.exception), "unknown operation keys: 'from', 'x'")

    def test_rejects_from_key_for_move_and_copy(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_operation({"op": "move", "path": "/a", "from": "/b"})

    def test_rejects_bad_op_type(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_operation({"op": 5, "path": "/a", "value": 1})


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_operations_returns_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_array_at_length_index(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
            [1, 3],
        )

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": "x"}]),
            {"a": ["x", 2]},
        )

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": {"b": [1, "x", None]}}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": {"b": [1, "x", None]}}]), doc)

    def test_operations_apply_in_order(self) -> None:
        ops = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": 1},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "replace", "path": "/list/0", "value": 10},
            {"op": "remove", "path": "/list/1"},
        ]
        self.assertEqual(apply_patch({}, ops), {"list": [10]})

    def test_accepts_patch_operation_objects(self) -> None:
        ops = [PatchOperation("add", "/a", 1), PatchOperation("remove", "/a")]
        self.assertEqual(apply_patch({}, ops), {})

    def test_accepts_any_iterable(self) -> None:
        ops = (r for r in [{"op": "add", "path": "/a", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_escaped_keys_address_literal_names(self) -> None:
        self.assertEqual(
            apply_patch({"a/b": 1, "c~d": 2}, [{"op": "replace", "path": "/a~1b", "value": 3}, {"op": "remove", "path": "/c~0d"}]),
            {"a/b": 3},
        )

    def test_input_document_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 9}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, {"a": [1, {"b": 2}]})

    def test_inserted_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_bool_is_distinct_from_int_in_test(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_numeric_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_distinguishes_list_length_and_keys(self) -> None:
        for doc, value in (({"a": [1]}, [1, 2]), ({"a": {"x": 1}}, {"y": 1}), ({"a": {"x": 1}}, [1])):
            with self.subTest(doc=doc, value=value), self.assertRaises(PatchApplyError):
                apply_patch(doc, [{"op": "test", "path": "/a", "value": value}])

    def test_test_null_does_not_match_zero_or_empty(self) -> None:
        for doc in ({"a": 0}, {"a": ""}, {"a": []}):
            with self.subTest(doc=doc), self.assertRaises(PatchApplyError):
                apply_patch(doc, [{"op": "test", "path": "/a", "value": None}])


class TestApplyPatchAtomicity(unittest.TestCase):
    def test_failure_returns_nothing_and_leaves_input_intact(self) -> None:
        doc = {"a": 1}
        ops = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, ops)
        self.assertEqual(doc, {"a": 1})

    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"list": [1]}
        ops = [
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "test", "path": "/list", "value": [1]},
        ]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, ops)
        self.assertEqual(doc, {"list": [1]})

    def test_validation_happens_before_any_apply(self) -> None:
        doc = {"a": 1}
        ops = [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/a"}]
        with self.assertRaises(PatchValidationError):
            apply_patch(doc, ops)
        self.assertEqual(doc, {"a": 1})

    def test_error_message_names_failing_operation(self) -> None:
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "replace", "path": "/zz", "value": 1}])
        self.assertIn("operation 1 (replace '/zz')", str(ctx.exception))


class TestApplyPatchErrors(unittest.TestCase):
    def assertApplyFails(self, doc: object, record: dict) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, [record])

    def test_add_into_missing_parent(self) -> None:
        self.assertApplyFails({}, {"op": "add", "path": "/a/b", "value": 1})

    def test_add_into_scalar_parent(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})

    def test_array_add_out_of_range(self) -> None:
        self.assertApplyFails([1], {"op": "add", "path": "/2", "value": 1})

    def test_array_index_leading_zero_or_sign_rejected(self) -> None:
        for path in ("/01", "/+1", "/-1", "/1.0", "/ 1", "/x"):
            with self.subTest(path=path):
                self.assertApplyFails([1, 2], {"op": "replace", "path": path, "value": 0})

    def test_dash_not_valid_for_replace_remove_or_test(self) -> None:
        self.assertApplyFails([1], {"op": "replace", "path": "/-", "value": 0})
        self.assertApplyFails([1], {"op": "remove", "path": "/-"})
        self.assertApplyFails([1], {"op": "test", "path": "/-", "value": 1})

    def test_remove_missing_member(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "remove", "path": "/b"})

    def test_remove_out_of_range_element(self) -> None:
        self.assertApplyFails([1], {"op": "remove", "path": "/1"})

    def test_remove_root_rejected(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "remove", "path": ""})

    def test_replace_missing_member(self) -> None:
        self.assertApplyFails({}, {"op": "replace", "path": "/a", "value": 1})

    def test_replace_out_of_range_element(self) -> None:
        self.assertApplyFails([1], {"op": "replace", "path": "/1", "value": 1})

    def test_test_missing_path(self) -> None:
        self.assertApplyFails({}, {"op": "test", "path": "/a", "value": 1})

    def test_test_descends_into_scalar(self) -> None:
        self.assertApplyFails({"a": 1}, {"op": "test", "path": "/a/b", "value": 1})

    def test_test_array_out_of_range(self) -> None:
        self.assertApplyFails([1], {"op": "test", "path": "/3", "value": 1})

    def test_apply_error_is_patch_error_and_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


class TestApplyPatchInputValidation(unittest.TestCase):
    def test_operations_must_not_be_string_or_mapping(self) -> None:
        for bad in ("add", b"add", {"op": "add", "path": "/a", "value": 1}, None, 5):
            with self.subTest(operations=bad), self.assertRaises(PatchValidationError):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({}, ["add /a 1"])

    def test_mixed_records_validated(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({}, [PatchOperation("add", "/a", 1), {"op": "add", "path": "/b"}])

    def test_validation_errors_are_patch_errors(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "nope", "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
