import copy
import unittest

from repo_ready.d30b_json_patch_153 import (
    MAX_DEPTH,
    UNSET,
    JsonPatchError,
    PatchOperation,
    PatchOperationError,
    PatchValidationError,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_empty_token_is_empty_key(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_escapes_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        # "~01" must become "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, ["/a"], b"/a"):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    parse_pointer(bad)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    parse_pointer(bad)

    def test_newline_is_an_ordinary_key_character(self) -> None:
        # RFC 6901 only reserves "/" and "~"; a trailing newline is a key char.
        self.assertEqual(parse_pointer("/a\n"), ("a\n",))


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_plain_json(self) -> None:
        validate_json_value({"a": [1, 2.5, "x", None, True, {}], "b": []})

    def test_rejects_non_finite_float(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    validate_json_value(bad)

    def test_accepts_huge_int_without_overflow(self) -> None:
        validate_json_value(10**400)

    def test_rejects_non_str_keys(self) -> None:
        with self.assertRaises(PatchValidationError):
            validate_json_value({1: "x"})

    def test_rejects_unhashable_and_foreign_types(self) -> None:
        for bad in ({1, 2}, (1, 2), object(), b"x", bytearray(b"x")):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    validate_json_value(bad)

    def test_rejects_nested_foreign_type(self) -> None:
        with self.assertRaises(PatchValidationError):
            validate_json_value({"a": [1, {2}]})

    def test_rejects_cycles(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(PatchValidationError):
            validate_json_value(cyclic)
        cyclic_dict: dict = {}
        cyclic_dict["self"] = cyclic_dict
        with self.assertRaises(PatchValidationError):
            validate_json_value(cyclic_dict)

    def test_shared_but_acyclic_is_fine(self) -> None:
        shared = [1]
        validate_json_value({"a": shared, "b": shared})

    def test_depth_limit(self) -> None:
        deep: object = 0
        for _ in range(MAX_DEPTH):
            deep = [deep]
        validate_json_value(deep)
        too_deep = [deep]
        with self.assertRaises(PatchValidationError):
            validate_json_value(too_deep)


class TestPatchOperation(unittest.TestCase):
    def test_add_requires_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("add", "/a")

    def test_null_is_a_real_value(self) -> None:
        op = PatchOperation("replace", "/a", None)
        self.assertIsNone(op.value)

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("remove", "/a", 1)

    def test_remove_without_value_is_ok(self) -> None:
        self.assertIs(PatchOperation("remove", "/a").value, UNSET)

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "", None, ["add"]):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    PatchOperation(bad, "/a", 1)

    def test_bad_path_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("add", "a", 1)

    def test_bad_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation("add", "/a", float("nan"))

    def test_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]


class TestParsePatch(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                PatchOperation("test", "/a", 1),
            ]
        )
        self.assertEqual(
            [o.op for o in ops], ["add", "remove", "test"]
        )
        self.assertIs(ops[1].value, UNSET)

    def test_empty_patch_is_ok(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_rejects_non_list_patch(self) -> None:
        for bad in (None, {}, "", {"op": "add"}, 0, False):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    parse_patch(bad)

    def test_rejects_non_record_item(self) -> None:
        for bad in ([], "add", None, 1, ("add", "/a", 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    parse_patch([bad])

    def test_missing_op_or_path(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "value": 1}])

    def test_unknown_record_key_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_str_record_key_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, 3: 4}])

    def test_wrong_field_types_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": ["/a"], "value": 1}])
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": "/a", "value": {1}}])


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_to_empty_array_at_zero(self) -> None:
        self.assertEqual(
            apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]),
            ["x"],
        )

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
            [1],
        )

    def test_add_null_value(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": None}]),
            {"a": None},
        )

    def test_add_under_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]),
            [2, 3],
        )

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_out_of_range_index_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
            {"a": 5},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 7}]),
            [1, 7],
        )

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_array_dash_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "replace", "path": "", "value": {"x": 1}}]),
            {"x": 1},
        )


class TestApplyTest(unittest.TestCase):
    def test_matching_test_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]),
            doc,
        )

    def test_mismatch_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_root_test(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {}}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_equals_float_numerically(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_null_only_equals_null(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": 0}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])

    def test_objects_compare_by_keys_and_values(self) -> None:
        apply_patch(
            {"a": {"x": 1, "y": [2]}},
            [{"op": "test", "path": "/a", "value": {"y": [2], "x": 1}}],
        )
        with self.assertRaises(PatchOperationError):
            apply_patch(
                {"a": {"x": 1}},
                [{"op": "test", "path": "/a", "value": {"x": 1, "y": 1}}],
            )

    def test_arrays_compare_by_length_and_order(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [2, 1]}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])


class TestJsonEqual(unittest.TestCase):
    def test_type_strictness(self) -> None:
        self.assertTrue(json_equal("a", "a"))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(None, []))
        self.assertTrue(json_equal(None, None))
        self.assertTrue(json_equal(True, True))
        self.assertFalse(json_equal(True, False))

    def test_large_int_vs_float_does_not_overflow(self) -> None:
        self.assertFalse(json_equal(10**400, 1.0))


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})

    def test_patch_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch(
            {}, [{"op": "add", "path": "/a", "value": value}]
        )
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": 2})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestApplyInputValidation(unittest.TestCase):
    def test_rejects_invalid_document(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({"a": float("nan")}, [])
        with self.assertRaises(PatchValidationError):
            apply_patch({1, 2}, [])

    def test_rejects_invalid_patch_container(self) -> None:
        for bad in (None, {}, "", 0):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchValidationError):
                    apply_patch({}, bad)

    def test_validation_error_is_a_json_patch_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a", "from": "/b"}])

    def test_operation_error_is_a_json_patch_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_malformed_later_record_rejected_before_any_change(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchValidationError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a"},
                    {"op": "add", "path": "/b"},
                ],
            )
        self.assertEqual(doc, {"a": 1})

    def test_path_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/" + "9" * 40}])

    def test_index_with_newline_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/0\n"}])

    def test_error_reports_failing_index(self) -> None:
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(
                {},
                [
                    {"op": "add", "path": "/a", "value": 1},
                    {"op": "remove", "path": "/zz"},
                ],
            )
        self.assertEqual(ctx.exception.index, 1)


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": 1, "a": [1, 2, {"k": "v"}]}
        patch = [
            {"op": "add", "path": "/m", "value": 0},
            {"op": "remove", "path": "/a/0"},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
