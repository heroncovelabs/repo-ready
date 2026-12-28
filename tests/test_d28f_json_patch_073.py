import copy
import math
import unittest

from repo_ready.d28f_json_patch_073 import (
    MAX_DEPTH,
    MISSING,
    JsonPatchError,
    JsonPatchTestFailed,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


def _cyclic() -> dict:
    d: dict = {}
    d["self"] = d
    return d


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


class TestAddHappyPath(unittest.TestCase):
    def test_add_new_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_index_inserts_before(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value_is_allowed(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": None}]), {"x": None})


class TestRemoveReplaceTestHappyPath(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": {"k": 1}}]), {"k": 1})

    def test_test_passes_and_document_unchanged(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2]}]), doc)

    def test_test_root_pointer(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}]), {"a": 1})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)
        self.assertIsNot(out["a"], doc["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
            {"op": "remove", "path": "/x"},
            {"op": "add", "path": "/y", "value": 3},
        ]
        self.assertEqual(apply_patch({}, patch), {"y": 3})

    def test_empty_string_key_and_escaped_tokens(self) -> None:
        doc = {"": 0, "a/b": 1, "m~n": 2}
        out = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 10},
                                {"op": "replace", "path": "/m~0n", "value": 20},
                                {"op": "replace", "path": "/", "value": 30}])
        self.assertEqual(out, {"": 30, "a/b": 10, "m~n": 20})

    def test_nested_pointer(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a/b/0/c", "value": 2}]),
            {"a": {"b": [{"c": 2}]}},
        )

    def test_values_are_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        out["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_patch_operation_objects_accepted(self) -> None:
        op = PatchOperation(op="add", path="/z", value=1)
        self.assertEqual(apply_patch({}, [op]), {"z": 1})

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/z", "value": 1},)), {"z": 1})

    def test_bool_and_int_values_stored_as_given(self) -> None:
        out = apply_patch({}, [{"op": "add", "path": "/t", "value": True},
                               {"op": "add", "path": "/i", "value": 10**30}])
        self.assertIs(out["t"], True)
        self.assertEqual(out["i"], 10**30)


class TestAtomicRollback(unittest.TestCase):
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
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2},
                              {"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(doc, {"a": 1})

    def test_patch_values_not_mutated_on_failure(self) -> None:
        patch = [{"op": "add", "path": "/x", "value": {"k": [1]}},
                 {"op": "remove", "path": "/nope"}]
        snapshot = copy.deepcopy(patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, patch)
        self.assertEqual(patch, snapshot)


class TestPointerEdgeCases(unittest.TestCase):
    def test_parse_pointer_forms(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a~1b/m~0n/0"), ("a/b", "m~n", "0"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_pointers_rejected(self) -> None:
        for path in ("a", "a/b", "/~2", "/a~", "~1", " /a"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(path)

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_and_non_digit_index_rejected(self) -> None:
        for path in ("/-1", "/+1", "/1.0", "/ 1", "/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "replace", "path": path, "value": 0}])

    def test_unicode_digit_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/\u0661", "value": 0}])

    def test_huge_index_rejected_without_int_conversion_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/" + "9" * 5000, "value": 0}])

    def test_dash_is_not_valid_for_replace_or_remove(self) -> None:
        for op in ("replace", "remove"):
            with self.subTest(op=op):
                record = {"op": op, "path": "/-"}
                if op == "replace":
                    record["value"] = 1
                with self.assertRaises(JsonPatchError):
                    apply_patch([1], [record])

    def test_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_traverse_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_add_to_scalar_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(5, [{"op": "add", "path": "/x", "value": 0}])


class TestOperationErrors(unittest.TestCase):
    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_test_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_mismatch_raises_test_failed(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_is_type_strict_for_bool_vs_int(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_is_type_strict_for_null_and_str(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": ""}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_numeric_equality_int_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_checks_array_length_and_key_sets(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"y": 1}}])


class TestJsonEqual(unittest.TestCase):
    def test_equal_cases(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertTrue(json_equal([1, {"a": "b"}], [1, {"a": "b"}]))
        self.assertTrue(json_equal(2, 2.0))

    def test_unequal_cases(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal("", None))

    def test_big_int_against_float_does_not_overflow(self) -> None:
        self.assertFalse(json_equal(10**400, 1.0))


class TestPatchValidation(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in ({"op": "add"}, "add", None, 5, b"x"):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, patch)

    def test_record_must_be_dict(self) -> None:
        for record in ([["add", "/a", 1]], "add", None, 3):
            with self.subTest(record=record):
                with self.assertRaises(JsonPatchError):
                    parse_patch([record])

    def test_missing_op_or_path_rejected(self) -> None:
        for record in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(record=record):
                with self.assertRaises(JsonPatchError):
                    parse_patch([record])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, 1: 2}])

    def test_unsupported_ops_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1, ["add"]):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": op, "path": "/a", "value": 1}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": op, "path": "/a"}])

    def test_value_forbidden_for_remove(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_path_must_be_str(self) -> None:
        for path in (None, 1, ["a"], b"/a"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": "remove", "path": path}])

    def test_lone_surrogate_in_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/\ud800"}])

    def test_lone_surrogate_in_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": "\udc00"}])

    def test_nan_and_infinity_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf, {"k": [math.nan]}):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_non_json_value_types_rejected(self) -> None:
        class Sub(str):
            pass

        for value in ((1, 2), {1, 2}, b"x", object(), Sub("x"), 1j):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_non_str_object_key_in_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": {1: "x"}}])

    def test_cyclic_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": _cyclic()}])

    def test_excessive_nesting_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json_value(_nested(MAX_DEPTH + 5))

    def test_nesting_at_limit_accepted(self) -> None:
        validate_json_value(_nested(MAX_DEPTH - 1))

    def test_invalid_document_rejected(self) -> None:
        for doc in ({1: "x"}, (1,), {1, 2}, math.nan, _cyclic()):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [])

    def test_patch_operation_validates_itself(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="bogus", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="a")

    def test_patch_operation_default_value_is_missing(self) -> None:
        self.assertIs(PatchOperation(op="remove", path="/a").value, MISSING)

    def test_null_value_is_not_missing(self) -> None:
        op = PatchOperation(op="replace", path="/a", value=None)
        self.assertIsNone(op.value)

    def test_null_entry_in_patch_list_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [None])

    def test_error_message_names_operation_position(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bad", "path": "/a"}])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
