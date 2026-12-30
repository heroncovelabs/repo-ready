import copy
import dataclasses
import math
import unittest

from repo_ready.d30b_json_patch_103 import (
    MAX_DEPTH,
    MISSING,
    InvalidInputError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_inserts_before_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value_is_allowed(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": None}]), {"x": None})

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_at_length_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_dash_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


class TestTest(unittest.TestCase):
    def test_matching_value_passes(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": 2}]}, [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}]), {"a": [1, {"b": 2}]})

    def test_mismatch_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_zero_is_not_false(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_equals_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_object_key_order_ignored(self) -> None:
        apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])

    def test_list_order_matters(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [2, 1]}])

    def test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_split(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_tilde1_unescapes_to_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))

    def test_tilde0_unescapes_to_tilde(self) -> None:
        self.assertEqual(parse_pointer("/a~0b"), ("a~b",))

    def test_escape_order_is_rfc_order(self) -> None:
        # "~01" must become "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_valid_member_name(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_escaped_key_roundtrip(self) -> None:
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "replace", "path": "/a~1b", "value": 2}]), {"a/b": 2})

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            parse_pointer("a/b")

    def test_bare_tilde_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            parse_pointer("/a~")

    def test_unknown_tilde_escape_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            parse_pointer("/a~2")

    def test_non_str_pointer_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            parse_pointer(None)

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_digit_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/x", "value": 0}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/" + "9" * 5000, "value": 0}])

    def test_descend_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a/b", "value": 0}])

    def test_newline_after_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/1\n", "value": 0}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/0", "value": 0},
            {"op": "replace", "path": "/b/c", "value": 99},
            {"op": "test", "path": "/b/c", "value": 1},
        ]
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(document, snapshot)

    def test_success_does_not_alias_input(self) -> None:
        document = {"a": {"x": 1}}
        result = apply_patch(document, [{"op": "replace", "path": "/a/x", "value": 2}])
        self.assertEqual(document, {"a": {"x": 1}})
        self.assertEqual(result, {"a": {"x": 2}})

    def test_patch_value_is_copied_not_shared(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_later_op_sees_earlier_op(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
        ])
        self.assertEqual(result, {"a": [1]})

    def test_error_reports_index_op_and_path(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "remove", "path": "/x"}])
        self.assertEqual((ctx.exception.index, ctx.exception.op, ctx.exception.path), (0, "remove", "/x"))
        self.assertIsInstance(ctx.exception, JsonPatchError)


class TestPatchValidation(unittest.TestCase):
    def assertInvalid(self, patch: object) -> None:
        with self.assertRaises(InvalidInputError):
            apply_patch({}, patch)

    def test_patch_must_be_list(self) -> None:
        self.assertInvalid({"op": "add", "path": "/a", "value": 1})

    def test_patch_string_rejected(self) -> None:
        self.assertInvalid("[]")

    def test_patch_none_rejected(self) -> None:
        self.assertInvalid(None)

    def test_entry_must_be_object(self) -> None:
        self.assertInvalid([["add", "/a", 1]])

    def test_entry_missing_op(self) -> None:
        self.assertInvalid([{"path": "/a", "value": 1}])

    def test_entry_missing_path(self) -> None:
        self.assertInvalid([{"op": "add", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_str_member_name_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": 1, 2: 3, "x": 4}])

    def test_unsupported_op_rejected(self) -> None:
        self.assertInvalid([{"op": "move", "path": "/a", "from": "/b"}])

    def test_op_must_be_str(self) -> None:
        self.assertInvalid([{"op": ["add"], "path": "/a", "value": 1}])

    def test_op_is_case_sensitive(self) -> None:
        self.assertInvalid([{"op": "ADD", "path": "/a", "value": 1}])

    def test_path_must_be_str(self) -> None:
        self.assertInvalid([{"op": "add", "path": 1, "value": 1}])

    def test_add_requires_value(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a"}])

    def test_replace_requires_value(self) -> None:
        self.assertInvalid([{"op": "replace", "path": "/a"}])

    def test_test_requires_value(self) -> None:
        self.assertInvalid([{"op": "test", "path": "/a"}])

    def test_remove_rejects_value(self) -> None:
        self.assertInvalid([{"op": "remove", "path": "/a", "value": 1}])

    def test_bad_pointer_rejected(self) -> None:
        self.assertInvalid([{"op": "remove", "path": "a"}])

    def test_nan_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": math.nan}])

    def test_infinite_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": math.inf}])

    def test_tuple_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": (1, 2)}])

    def test_set_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": {1}}])

    def test_non_str_key_in_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": {1: 2}}])

    def test_huge_int_value_is_accepted_without_overflow(self) -> None:
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": big}]), {"a": big})

    def test_too_deep_value_rejected(self) -> None:
        value: object = 1
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        self.assertInvalid([{"op": "add", "path": "/a", "value": value}])

    def test_parse_patch_returns_operations_in_order(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": 1}])
        self.assertEqual(ops, (PatchOperation("remove", "/a"), PatchOperation("add", "/b", 1)))

    def test_parse_patch_accepts_tuple(self) -> None:
        self.assertEqual(parse_patch(({"op": "remove", "path": "/a"},)), (PatchOperation("remove", "/a"),))


class TestDocumentValidation(unittest.TestCase):
    def test_document_tuple_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            apply_patch((1, 2), [])

    def test_document_nan_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            apply_patch({"a": math.nan}, [])

    def test_document_non_str_key_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            apply_patch({None: 1}, [])

    def test_document_set_rejected(self) -> None:
        with self.assertRaises(InvalidInputError):
            apply_patch([{1}], [])

    def test_scalar_document_accepted(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "replace", "path": "", "value": 6}]), 6)

    def test_none_document_accepted(self) -> None:
        self.assertIsNone(apply_patch(None, []))


class TestPatchOperation(unittest.TestCase):
    def test_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_default_value_is_missing_sentinel(self) -> None:
        self.assertIs(PatchOperation("remove", "/a").value, MISSING)

    def test_op_must_be_str_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation(1, "/a", 1)  # type: ignore[arg-type]

    def test_path_must_be_str_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation("add", None, 1)  # type: ignore[arg-type]

    def test_unknown_op_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation("copy", "/a", 1)

    def test_add_without_value_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation("add", "/a")

    def test_remove_with_value_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation("remove", "/a", 1)

    def test_invalid_value_on_construction(self) -> None:
        with self.assertRaises(InvalidInputError):
            PatchOperation("add", "/a", float("nan"))


class TestHelpers(unittest.TestCase):
    def test_validate_accepts_nested_json(self) -> None:
        validate_json_value({"a": [1, 2.5, "x", None, True, {"b": []}]})

    def test_json_equal_nested_true(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))

    def test_json_equal_different_lengths(self) -> None:
        self.assertFalse(json_equal([1], [1, 1]))

    def test_json_equal_different_keys(self) -> None:
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))

    def test_json_equal_type_mismatch(self) -> None:
        self.assertFalse(json_equal("1", 1))


if __name__ == "__main__":
    unittest.main()
