import copy
import math
import unittest

from repo_ready.d30a_json_patch_003 import (
    MAX_DEPTH,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestApplyHappyPaths(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_index_equal_to_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_empty_path_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_replace_empty_path_replaces_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_test_passes_and_leaves_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "c"}]), doc)

    def test_test_empty_path_on_root(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": 1},
            {"op": "replace", "path": "/list/0", "value": 2},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": [2]})

    def test_nested_path_addressing(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a/b/0/c", "value": 2}])
        self.assertEqual(result, {"a": {"b": [{"c": 2}]}})

    def test_pointer_escapes_tilde_and_slash(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_empty_string_key_is_addressable(self) -> None:
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_value_may_be_null_and_falsy(self) -> None:
        for value in (None, False, 0, "", [], {}):
            with self.subTest(value=value):
                result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
                self.assertEqual(result, {"k": value})

    def test_big_integer_and_float_values_round_trip(self) -> None:
        big = 10 ** 400
        result = apply_patch({}, [
            {"op": "add", "path": "/big", "value": big},
            {"op": "add", "path": "/f", "value": 1.5},
        ])
        self.assertEqual(result, {"big": big, "f": 1.5})


class TestAtomicity(unittest.TestCase):
    def test_failure_in_middle_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_raises_and_does_not_return_partial(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({"a": 1}, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 1},
            ])
        self.assertIn("patch[1]", str(ctx.exception))

    def test_returned_document_does_not_alias_inputs(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_patch_value_is_copied_not_shared(self) -> None:
        patch = [{"op": "add", "path": "/v", "value": [1]}]
        result = apply_patch({}, patch)
        result["v"].append(2)
        self.assertEqual(patch[0]["value"], [1])

    def test_input_document_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}])
        self.assertEqual(doc, snapshot)


class TestTestOperationEquality(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_equals_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_object_key_order_irrelevant(self) -> None:
        apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])

    def test_array_order_matters(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [2, 1]}])

    def test_null_only_equals_null(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": 0}])
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])

    def test_json_equal_handles_mismatched_types(self) -> None:
        self.assertFalse(json_equal([1], {"0": 1}))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertTrue(json_equal([{"a": [1.0]}], [{"a": [1]}]))


class TestPointerErrors(unittest.TestCase):
    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "a", "value": 2}])

    def test_invalid_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(path=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_pointer_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_pointer_wrong_type(self) -> None:
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(path=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_dash_cannot_be_read_or_replaced(self) -> None:
        for op in ("replace", "remove"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch([1], [{"op": op, "path": "/-", "value": 2} if op == "replace" else {"op": op, "path": "/-"}])

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_descending_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_addressing_scalar_target_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])


class TestArrayIndexBoundaries(unittest.TestCase):
    def test_index_past_end_rejected_for_add(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_index_past_end_rejected_for_remove_and_replace(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_remove_from_empty_array_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])

    def test_add_to_empty_array_at_zero(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self) -> None:
        for bad in ("a", "-1", "1.0", " 1", "+1", ""):
            with self.subTest(index=bad), self.assertRaises(JsonPatchError):
                apply_patch([1], [{"op": "replace", "path": "/" + bad, "value": 0}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        huge = "9" * 5000
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/" + huge, "value": 0}])

    def test_index_through_array_in_intermediate_step(self) -> None:
        doc = [[1], [2]]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1/-", "value": 3}]), [[1], [2, 3]])


class TestRemoveAndReplaceErrors(unittest.TestCase):
    def test_remove_missing_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_replace_missing_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_test_missing_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_array_index_mismatch(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/0", "value": 2}])


class TestParsePatchValidation(unittest.TestCase):
    def test_returns_operations_in_order(self) -> None:
        ops = parse_patch([
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
        ])
        self.assertEqual(ops, (
            PatchOperation(op="add", path="/a", value=1),
            PatchOperation(op="remove", path="/b", value=None),
        ))

    def test_empty_list_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_operation_is_frozen(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        with self.assertRaises(Exception):
            op.path = "/b"  # type: ignore[misc]

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, None, "x", ()):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)

    def test_record_must_be_dict(self) -> None:
        for bad in (["add", "/a"], None, "add", 1):
            with self.subTest(record=bad), self.assertRaises(JsonPatchError):
                parse_patch([bad])

    def test_record_missing_op_or_path(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(record=bad), self.assertRaises(JsonPatchError):
                parse_patch([bad])

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, 1, ["add"], {"add": 1}):
            with self.subTest(op=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": bad, "path": "", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_path_type_checked_before_use(self) -> None:
        for bad in (None, 1, ["/a"], {"p": "/a"}, True):
            with self.subTest(path=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "remove", "path": bad}])

    def test_unhashable_op_does_not_raise_type_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": [], "path": ""}])

    def test_value_with_non_json_type_rejected(self) -> None:
        for bad in ({1, 2}, (1, 2), b"x", object(), complex(1, 0)):
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])

    def test_value_with_non_finite_float_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])

    def test_value_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": {1: "x"}}])

    def test_nested_non_json_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": [1, {"k": {2}}]}])

    def test_value_depth_limit(self) -> None:
        deep = []
        node = deep
        for _ in range(MAX_DEPTH + 5):
            node.append([])
            node = node[0]
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": deep}])

    def test_value_at_depth_limit_accepted(self) -> None:
        nested = None
        for _ in range(MAX_DEPTH - 1):
            nested = [nested]
        parse_patch([{"op": "add", "path": "/a", "value": nested}])


class TestApplyInputValidation(unittest.TestCase):
    def test_document_non_json_rejected(self) -> None:
        for bad in ({1, 2}, (1,), object(), {"a": float("nan")}, {1: 2}):
            with self.subTest(doc=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_document_depth_limit(self) -> None:
        deep = None
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            apply_patch(deep, [])

    def test_patch_none_or_wrong_type(self) -> None:
        for bad in (None, {}, "", 0):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, bad)

    def test_invalid_patch_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "nope", "path": ""}])


class TestJsonEqualEdgeCases(unittest.TestCase):
    def test_none_and_empty_containers_differ(self) -> None:
        self.assertFalse(json_equal(None, []))
        self.assertFalse(json_equal(None, {}))
        self.assertFalse(json_equal("", None))
        self.assertFalse(json_equal(0, None))
        self.assertFalse(json_equal(False, []))

    def test_empty_containers_equal_themselves(self) -> None:
        self.assertTrue(json_equal([], []))
        self.assertTrue(json_equal({}, {}))
        self.assertTrue(json_equal("", ""))


if __name__ == "__main__":
    unittest.main()
