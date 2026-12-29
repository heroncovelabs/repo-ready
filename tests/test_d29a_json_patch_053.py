import copy
import dataclasses
import math
import unittest

from repo_ready.d29a_json_patch_053 import (
    MAX_DEPTH,
    SUPPORTED_OPS,
    UNSET,
    JsonPatchError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty_tuple(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        # ~01 must decode to "~1", not "/": ~1 is applied before ~0 per RFC 6901
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_escapes(self) -> None:
        for pointer in ("/a~", "/a~2", "/~", "/x~a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_non_str(self) -> None:
        for pointer in (None, 0, ["a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}])
        self.assertEqual(result, {"a": 9})

    def test_add_array_inserts_at_index(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_at_length_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_dash_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_index_past_length_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_nested(self) -> None:
        result = apply_patch({"a": {"b": []}}, [{"op": "add", "path": "/a/b/-", "value": "x"}])
        self.assertEqual(result, {"a": {"b": ["x"]}})

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_with_null_value(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": None}])
        self.assertEqual(result, {"a": None})

    def test_add_value_is_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_rejects_value_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]), [0, 2])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_end_position_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "s"}]), "s")


class TestTestOperation(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        result = apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}])
        self.assertEqual(result, doc)

    def test_failing_test_raises_patch_test_failed(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_is_subclass_of_json_patch_error(self) -> None:
        self.assertTrue(issubclass(PatchTestFailed, JsonPatchError))

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_root(self) -> None:
        apply_patch([1, 2], [{"op": "test", "path": "", "value": [1, 2]}])
        with self.assertRaises(PatchTestFailed):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [2, 1]}])

    def test_bool_is_not_equal_to_int(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_null_is_not_equal_to_missing_or_false(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_and_float_compare_numerically(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_string_is_not_equal_to_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_object_key_order_does_not_matter(self) -> None:
        apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])

    def test_object_key_set_must_match(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1, "b": 2}}])


class TestAtomicity(unittest.TestCase):
    def test_failure_midway_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/a", "value": 10},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_later_operation_sees_earlier_changes(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "test", "path": "/a/0", "value": 1},
            ],
        )
        self.assertEqual(result, {"a": [1]})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}])
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(result, {"a": {"b": 2}})

    def test_patch_accepts_tuple(self) -> None:
        result = apply_patch({}, ({"op": "add", "path": "/a", "value": 1},))
        self.assertEqual(result, {"a": 1})


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": 1, "a": [1, 2]}
        patch = [{"op": "add", "path": "/m", "value": {"k": True}}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a", "m"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
        ]
        self.assertEqual(apply_patch({}, patch), {"x": 2})


class TestParsePatchAndOperation(unittest.TestCase):
    def test_parse_returns_operations(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": 1}])
        self.assertEqual(
            ops,
            (
                PatchOperation(op="remove", path="/a"),
                PatchOperation(op="add", path="/b", value=1),
            ),
        )

    def test_parse_accepts_operation_objects(self) -> None:
        op = PatchOperation(op="add", path="/a", value=1)
        self.assertEqual(parse_patch([op]), (op,))
        self.assertEqual(apply_patch({}, [op]), {"a": 1})

    def test_parse_rejects_non_list(self) -> None:
        for patch in ({"op": "add"}, "add", None, 3, {"op": "remove", "path": "/a"}):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)

    def test_empty_patch_list_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_dict_record(self) -> None:
        for record in (["add", "/a", 1], "add", None, 1):
            with self.subTest(record=record):
                with self.assertRaises(JsonPatchError):
                    parse_patch([record])

    def test_rejects_dict_subclass_record(self) -> None:
        class Sub(dict):
            pass

        with self.assertRaises(JsonPatchError):
            parse_patch([Sub(op="remove", path="/a")])

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1, ["add"]):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": op, "path": "/a", "value": 1}])

    def test_rejects_missing_op_or_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "value": 1}])

    def test_rejects_unknown_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "extra": 1}])

    def test_rejects_non_str_member_names(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_rejects_missing_value_for_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": op, "path": "/a"}])

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": 0}])

    def test_error_names_the_bad_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertIn("operation[1]", str(ctx.exception))

    def test_supported_ops_constant(self) -> None:
        self.assertEqual(SUPPORTED_OPS, frozenset({"add", "remove", "replace", "test"}))


class TestPatchOperationValidation(unittest.TestCase):
    def test_remove_default_value_is_unset(self) -> None:
        self.assertIs(PatchOperation(op="remove", path="/a").value, UNSET)

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=None)

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="")

    def test_add_without_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")

    def test_none_is_a_real_value(self) -> None:
        op = PatchOperation(op="add", path="/a", value=None)
        self.assertIsNone(op.value)

    def test_falsy_values_are_real_values(self) -> None:
        for value in ([], "", 0, False, {}):
            with self.subTest(value=value):
                op = PatchOperation(op="replace", path="", value=value)
                self.assertEqual(op.value, value)
                self.assertIs(type(op.value), type(value))

    def test_invalid_path_rejected_at_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="a", value=1)

    def test_invalid_op_rejected_at_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a", value=1)

    def test_is_frozen(self) -> None:
        op = PatchOperation(op="add", path="/a", value=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]


class TestValueValidation(unittest.TestCase):
    def test_accepts_plain_json(self) -> None:
        validate_json_value(
            {"a": [1, 2.5, "s", None, True, {"b": []}]},
        )

    def test_accepts_huge_int_without_overflow(self) -> None:
        validate_json_value(10**400)
        apply_patch({}, [{"op": "add", "path": "/a", "value": 10**400}])
        apply_patch({"a": 10**400}, [{"op": "test", "path": "/a", "value": 10**400}])

    def test_huge_int_compared_with_float_does_not_overflow(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 10**400}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_rejects_non_finite_floats(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(value)
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": "add", "path": "/a", "value": value}])

    def test_rejects_non_json_types(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(value)

    def test_rejects_non_str_object_keys(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json_value({1: "a"})
        with self.assertRaises(JsonPatchError):
            validate_json_value({"a": {None: 1}})

    def test_rejects_nested_set_with_documented_error(self) -> None:
        # Unhashable nested structures must produce the documented error, not TypeError.
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": [[1], {2}]}])

    def test_rejects_document_with_bad_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {1, 2}}, [])

    def test_rejects_cycles_via_depth_limit(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            validate_json_value(cyclic)

    def test_depth_limit(self) -> None:
        nested: object = 1
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        with self.assertRaises(JsonPatchError):
            validate_json_value(nested)
        shallow: object = 1
        for _ in range(MAX_DEPTH - 2):
            shallow = [shallow]
        validate_json_value(shallow)

    def test_invalid_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch((1, 2), [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": math.nan}, [])


class TestPointerEdgeCases(unittest.TestCase):
    def test_escaped_key_addressing(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(result, {"a/b": 1})
        result = apply_patch(result, [{"op": "replace", "path": "/a~1b", "value": 2}])
        self.assertEqual(result, {"a/b": 2})

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_or_non_numeric_index_rejected(self) -> None:
        for token in ("-1", "a", "1.0", " 1", "+1"):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "test", "path": "/" + token, "value": 1}])

    def test_huge_index_rejected_without_int_conversion_error(self) -> None:
        huge = "9" * 5000
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/" + huge, "value": 1}])

    def test_index_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/0", "value": 1}])

    def test_dash_in_traversal_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [[1]]}, [{"op": "test", "path": "/a/-/0", "value": 1}])

    def test_dash_for_replace_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_empty_key_is_a_real_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/", "value": 1}])
        self.assertEqual(result, {"": 1})


if __name__ == "__main__":
    unittest.main()
