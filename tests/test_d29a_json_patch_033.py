import copy
import unittest

from repo_ready.d29a_json_patch_033 import (
    MAX_DEPTH,
    MISSING,
    OPERATIONS,
    JsonPatchError,
    JsonPatchTestFailed,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_escapes_are_unescaped(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))

    def test_escape_order_is_correct(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_tilde_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_json_types(self) -> None:
        validate_json_value({"a": [1, 2.5, "x", True, None, {"b": []}]})

    def test_rejects_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(value)

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json_value({1: "x"})

    def test_rejects_unsupported_types(self) -> None:
        for value in (set(), (1,), b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(value)

    def test_rejects_cycles(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            validate_json_value(cyclic)

    def test_depth_limit_boundary(self) -> None:
        ok: object = None
        for _ in range(MAX_DEPTH):
            ok = [ok]
        validate_json_value(ok)
        too_deep: object = None
        for _ in range(MAX_DEPTH + 1):
            too_deep = [too_deep]
        with self.assertRaises(JsonPatchError):
            validate_json_value(too_deep)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self) -> None:
        self.assertTrue(json_equal(1, 1.0))

    def test_none_only_equals_none(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, []))

    def test_object_key_order_ignored(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_list_length_and_order_matter(self) -> None:
        self.assertTrue(json_equal([1, [2]], [1, [2]]))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal([1], [1, 1]))

    def test_mixed_types_are_unequal(self) -> None:
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        self.assertIs(op.value, MISSING)

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)

    def test_add_requires_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op=op, path="/a")

    def test_none_is_a_valid_value(self) -> None:
        op = PatchOperation(op="add", path="/a", value=None)
        self.assertIsNone(op.value)

    def test_rejects_unknown_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a", value=1)

    def test_rejects_unhashable_operation_without_type_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op=["add"], path="/a", value=1)  # type: ignore[arg-type]

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path=["/a"], value=1)  # type: ignore[arg-type]

    def test_rejects_invalid_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="a", value=1)

    def test_rejects_invalid_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=float("nan"))

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, frozenset({"add", "remove", "replace", "test"}))


class TestParsePatch(unittest.TestCase):
    def test_parses_all_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 2},
            ]
        )
        self.assertEqual([o.op for o in ops], ["add", "remove", "replace", "test"])

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_list_patch(self) -> None:
        for patch in ({"op": "add"}, None, "x", ()):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_rejects_non_object_record(self) -> None:
        for record in ([], "add", None, 1):
            with self.subTest(record=record):
                with self.assertRaises(JsonPatchError):
                    parse_patch([record])

    def test_missing_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "value": 1}])

    def test_unknown_members_rejected_deterministically(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "x, y"):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "y": 1, "x": 1}])

    def test_rejects_non_string_op_without_type_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": 3, "value": 1}])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch(
                [
                    {"op": "add", "path": "/a", "value": 1},
                    {"op": "bogus", "path": "/a", "value": 1},
                ]
            )

    def test_validation_happens_before_any_application(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "add", "path": "/b", "value": 2}, {"op": "bogus", "path": "/a"}],
            )
        self.assertEqual(doc, {"a": 1})


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_array_index_beyond_length_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_nested_requires_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_array_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_array_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2]
        )

    def test_replace_missing_key_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_at_length_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class TestTestOperation(unittest.TestCase):
    def test_matching_test_passes(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_mismatch_raises_test_failed(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_mismatch_with_int(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_null_test(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_missing_path_is_error_not_failure(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertNotIsInstance(ctx.exception, JsonPatchTestFailed)

    def test_test_root(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1.0}}])

    def test_test_failed_is_a_json_patch_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchTestFailed, JsonPatchError))


class TestPointerResolution(unittest.TestCase):
    def test_nested_path(self) -> None:
        doc = {"a": [{"b~/c": 1}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a/0/b~0~1c", "value": 2}]),
            {"a": [{"b~/c": 2}]},
        )

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_digit_index_rejected(self) -> None:
        for token in ("a", "-1", "+1", "1.0", " 1", ""):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1], [{"op": "replace", "path": "/" + token, "value": 0}])

    def test_huge_index_rejected_without_overflow(self) -> None:
        huge = "9" * 5000
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/" + huge, "value": 0}])

    def test_dash_in_middle_of_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": []}, [{"op": "add", "path": "/-/x", "value": 0}])

    def test_empty_key_is_valid_object_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_descend_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 9},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})

    def test_result_does_not_alias_patch_value(self) -> None:
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_result_does_not_alias_input_document(self) -> None:
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [])
        result["a"]["b"] = 2
        self.assertEqual(doc, {"a": {"b": 1}})


class TestInputValidation(unittest.TestCase):
    def test_invalid_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("inf")}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {1, 2}}, [])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_empty_document_with_add(self) -> None:
        self.assertEqual(apply_patch(None, [{"op": "add", "path": "", "value": {}}]), {})

    def test_large_integers_are_preserved(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/n", "value": big}]), {"n": big})

    def test_patch_entry_with_unhashable_op_raises_json_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": {"x": 1}, "path": "/a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
