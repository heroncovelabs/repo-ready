import copy
import unittest

from repo_ready.d29a_json_patch_233 import (
    MISSING,
    InvalidPatchError,
    InvalidPointerError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    PatchTestFailedError,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ("a/b", "m~n", ""))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(InvalidPointerError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(InvalidPointerError):
                    parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(InvalidPointerError):
                    parse_pointer(pointer)


class TestAdd(unittest.TestCase):
    def test_adds_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]), {"a": 5})

    def test_inserts_at_array_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_appends_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_array_index_equal_to_length_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_array_index_past_length_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_root_add_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": None}]), {"x": None})

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_removes_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_removes_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_rejects_value_member(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])


class TestReplace(unittest.TestCase):
    def test_replaces_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replaces_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_end_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class TestTest(unittest.TestCase):
    def test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_fails_on_different_value(self) -> None:
        with self.assertRaises(PatchTestFailedError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_bool_does_not_equal_int(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_null_does_not_equal_missing_or_false(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])

    def test_numbers_compare_by_value(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_object_key_order_is_irrelevant(self) -> None:
        apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])

    def test_list_length_matters(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_root_test(self) -> None:
        apply_patch([1], [{"op": "test", "path": "", "value": [1]}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])


class TestPointerEscapesInPatch(unittest.TestCase):
    def test_escaped_key_is_addressed(self) -> None:
        self.assertEqual(
            apply_patch({"a/b": 1, "m~n": 2}, [{"op": "replace", "path": "/a~1b", "value": 3}]),
            {"a/b": 3, "m~n": 2},
        )
        self.assertEqual(
            apply_patch({"m~n": 2}, [{"op": "remove", "path": "/m~0n"}]),
            {},
        )


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 9},
            {"op": "replace", "path": "/b/c", "value": 4},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [])
        result["a"]["b"] = 2
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_patch_value_is_copied_not_shared(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_empty_patch_returns_copy(self) -> None:
        doc = [1, {"a": 2}]
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": 1},
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "replace", "path": "/b", "value": 3},
                {"op": "test", "path": "/b", "value": 3},
                {"op": "remove", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"b": 3})


class TestParsePatch(unittest.TestCase):
    def test_returns_operations(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])
        self.assertEqual(
            ops,
            (PatchOperation("add", "/a", 1), PatchOperation("remove", "/b")),
        )

    def test_empty_list_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_list_patch(self) -> None:
        for patch in (None, {}, "x", (), ({"op": "remove", "path": "/a"},)):
            with self.subTest(patch=patch):
                with self.assertRaises(InvalidPatchError):
                    parse_patch(patch)

    def test_rejects_non_object_operation(self) -> None:
        for entry in (None, [], "add", 1):
            with self.subTest(entry=entry):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([entry])

    def test_rejects_missing_op_or_path(self) -> None:
        for entry in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(entry=entry):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([entry])

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1, ["add"]):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([{"op": op, "path": "/a", "value": 1}])

    def test_rejects_missing_value_for_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([{"op": op, "path": "/a"}])

    def test_rejects_unexpected_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_rejects_non_string_member_names(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_rejects_bad_path(self) -> None:
        for path in ("a", None, 1, ["/a"]):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([{"op": "remove", "path": path}])

    def test_rejects_non_finite_and_unsupported_values(self) -> None:
        bad_values = (float("nan"), float("inf"), float("-inf"), (1, 2), {1, 2}, b"x", object())
        for value in bad_values:
            with self.subTest(value=repr(value)):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_rejects_non_string_object_keys_in_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": {1: "x"}}])

    def test_rejects_cyclic_value(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": cyclic}])

    def test_rejects_error_in_later_operation_with_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/b"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_is_error_subclass_of_base(self) -> None:
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(InvalidPatchError, ValueError))


class TestApplyInputValidation(unittest.TestCase):
    def test_rejects_invalid_document(self) -> None:
        for doc in ({1, 2}, (1,), {"a": float("nan")}, {1: 2}, [object()]):
            with self.subTest(doc=repr(doc)):
                with self.assertRaises(InvalidPatchError):
                    apply_patch(doc, [])

    def test_rejects_invalid_patch_container(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)

    def test_accepts_patch_operation_objects(self) -> None:
        ops = [PatchOperation("add", "/a", 1)]
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_rejects_mixed_patch_operation_list(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [PatchOperation("add", "/a", 1), {"op": "remove", "path": "/a"}])

    def test_patch_operation_rejects_invalid_fields(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("move", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPointerError):
            PatchOperation("remove", "a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", 5)

    def test_patch_operation_remove_default_is_missing(self) -> None:
        self.assertIs(PatchOperation("remove", "/a").value, MISSING)


class TestBoundaries(unittest.TestCase):
    def test_huge_array_index_is_out_of_range_not_crash(self) -> None:
        huge = "9" * 5000
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [{"op": "remove", "path": "/" + huge}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_non_digit_index_rejected(self) -> None:
        for token in ("-1", "+1", " 1", "1.0", "a", "\u0661"):
            with self.subTest(token=token):
                with self.assertRaises(PatchApplyError):
                    apply_patch([1, 2], [{"op": "remove", "path": "/" + token}])

    def test_large_integer_values_are_accepted(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": big}]), {"a": big})

    def test_deep_nesting_within_limit_is_accepted(self) -> None:
        value: list = []
        for _ in range(100):
            value = [value]
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": value}]), [value])

    def test_excessive_nesting_is_rejected(self) -> None:
        value: list = []
        for _ in range(600):
            value = [value]
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_empty_string_key_is_valid_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_empty_string_value_and_zero_are_valid(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": ""}, {"op": "add", "path": "/b", "value": 0}]),
            {"a": "", "b": 0},
        )

    def test_false_and_zero_values_are_not_treated_as_missing(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": False}]),
            {"a": False},
        )
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": []}]),
            {"a": []},
        )

    def test_empty_document_and_empty_patch(self) -> None:
        self.assertEqual(apply_patch({}, []), {})
        self.assertEqual(apply_patch([], []), [])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": 1, "a": [1, 2, 3]}
        patch = [
            {"op": "add", "path": "/m", "value": {"y": 1, "x": 2}},
            {"op": "remove", "path": "/a/0"},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))
        self.assertEqual(repr(first), repr(second))


class TestErrorHierarchy(unittest.TestCase):
    def test_apply_errors_derive_from_base(self) -> None:
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(PatchTestFailedError, PatchApplyError))
        self.assertTrue(issubclass(InvalidPointerError, ValueError))


if __name__ == "__main__":
    unittest.main()
