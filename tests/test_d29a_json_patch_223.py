"""Unit tests for the RFC 6902 JSON Patch subset (variant d29a-223)."""

from __future__ import annotations

import unittest

from repo_ready.d29a_json_patch_223 import (
    OPERATIONS,
    JsonPatchError,
    JsonPatchTestError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class ParsePatchTests(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_parses_typed_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="add", path="/a", value=1),
                PatchOperation(op="remove", path="/b"),
            ),
        )

    def test_accepts_patch_operation_instances(self) -> None:
        op = PatchOperation(op="test", path="/a", value=None)
        self.assertEqual(parse_patch((op,)), (op,))

    def test_rejects_non_list_patch(self) -> None:
        for bad in ({"op": "add"}, "abc", None, 3):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)

    def test_rejects_non_mapping_operation(self) -> None:
        for bad in ("add", ["add"], None, 1):
            with self.subTest(item=bad), self.assertRaises(JsonPatchError):
                parse_patch([bad])

    def test_rejects_unknown_members(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "unknown members"):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_rejects_non_string_member_names(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "unknown members"):
            parse_patch([{"op": "add", "path": "/a", "value": 1, 5: "x"}])

    def test_rejects_unsupported_op(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, ["add"]):
            with self.subTest(op=bad), self.assertRaisesRegex(JsonPatchError, "unsupported op"):
                parse_patch([{"op": bad, "path": "/a", "value": 1}])

    def test_rejects_missing_or_non_string_path(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "missing 'path'"):
            parse_patch([{"op": "remove"}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": 3}])

    def test_rejects_bad_pointer_with_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove", "path": "a"}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaisesRegex(JsonPatchError, "requires a value"):
                parse_patch([{"op": op, "path": "/a"}])

    def test_remove_takes_no_value(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "takes no value"):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_null_value_is_allowed(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": None}])
        self.assertIsNone(ops[0].value)

    def test_rejects_non_json_values(self) -> None:
        bad_values = [
            float("nan"),
            float("inf"),
            (1, 2),
            {1: "x"},
            {"a": object()},
            [set()],
        ]
        for bad in bad_values:
            with self.subTest(value=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class AddTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_at_index(self) -> None:
        doc = {"xs": [1, 3]}
        result = apply_patch(doc, [{"op": "add", "path": "/xs/1", "value": 2}])
        self.assertEqual(result, {"xs": [1, 2, 3]})

    def test_add_array_append_with_dash(self) -> None:
        result = apply_patch({"xs": [1]}, [{"op": "add", "path": "/xs/-", "value": 2}])
        self.assertEqual(result, {"xs": [1, 2]})

    def test_add_array_at_length_boundary(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_past_length_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "out of range"):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_into_missing_parent_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "not found"):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "cannot address"):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )


class RemoveReplaceTests(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_missing_key_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "not found"):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_array_item(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_array_out_of_range_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "out of range"):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_is_invalid(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "invalid array index"):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "whole document"):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_requires_existing_key(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "not found"):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 5}])

    def test_replace_array_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_leading_zero_index_fails(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "invalid array index"):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 9}])


class TestOperationTests(unittest.TestCase):
    def test_test_passes_and_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_mismatch_raises_test_error(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_path_raises_test_error(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_and_float_compare_equal(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_type_mismatch_is_not_equal(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": []}])

    def test_dict_comparison_ignores_order_but_checks_keys(self) -> None:
        apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_list_length_matters(self) -> None:
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])


class AtomicityTests(unittest.TestCase):
    def test_failure_rolls_back_and_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "nested": {"xs": [1]}}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/nested/xs/0", "value": 5},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "nested": {"xs": [1]}})

    def test_failed_test_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaisesRegex(JsonPatchTestError, "operation 1"):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_alias_input_or_value(self) -> None:
        doc = {"a": {"x": 1}}
        value = {"y": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        result["b"]["y"].append(2)
        result["a"]["x"] = 7
        self.assertEqual(doc, {"a": {"x": 1}})
        self.assertEqual(value, {"y": [1]})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            [],
            [
                {"op": "add", "path": "/-", "value": "a"},
                {"op": "add", "path": "/-", "value": "b"},
                {"op": "remove", "path": "/0"},
            ],
        )
        self.assertEqual(result, ["b"])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_invalid_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("nan")}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1,)}, [])

    def test_invalid_patch_rejected_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 1}, {"op": "bogus", "path": "/"}])
        self.assertEqual(doc, {"a": 1})

    def test_test_error_is_json_patch_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchTestError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
