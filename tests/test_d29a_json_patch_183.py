import dataclasses
import math
import unittest

from repo_ready.d29a_json_patch_183 import (
    MAX_DEPTH,
    UNSET,
    JsonPatchError,
    JsonPatchTestFailed,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_missing_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_bad_escape_is_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_is_rejected(self) -> None:
        for bad in (None, 0, ["/a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class TestPatchOperation(unittest.TestCase):
    def test_is_frozen_and_typed(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual((op.op, op.path, op.value), ("add", "/a", 1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, UNSET)

    def test_remove_with_value_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_add_replace_test_require_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                PatchOperation(op, "/a")

    def test_null_is_a_valid_value(self) -> None:
        self.assertIsNone(PatchOperation("add", "/a", None).value)

    def test_unsupported_operation_is_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                PatchOperation(op, "/a", 1)

    def test_non_string_path_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", None, 1)

    def test_non_json_value_is_rejected(self) -> None:
        bad_values = [
            math.nan,
            math.inf,
            (1, 2),
            {1, 2},
            object(),
            {"a": {1: "non-string key"}},
            [b"bytes"],
            "\ud800",
        ]
        for value in bad_values:
            with self.subTest(value=repr(value)), self.assertRaises(JsonPatchError):
                PatchOperation("add", "/a", value)

    def test_huge_integer_is_accepted_without_overflow(self) -> None:
        big = 10 ** 400
        self.assertEqual(PatchOperation("add", "/a", big).value, big)

    def test_too_deep_value_is_rejected(self) -> None:
        nested: list = []
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", nested)

    def test_self_referencing_value_is_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", cyclic)


class TestParsePatch(unittest.TestCase):
    def test_parses_records_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(
            ops,
            (PatchOperation("add", "/a", 1), PatchOperation("remove", "/b")),
        )

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_non_list_patch_is_rejected(self) -> None:
        for bad in ({"op": "add"}, "add", None, 0):
            with self.subTest(patch=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)

    def test_non_object_record_is_rejected(self) -> None:
        for bad in ([], "add", None, 1):
            with self.subTest(record=bad), self.assertRaises(JsonPatchError):
                parse_patch([bad])

    def test_missing_op_or_path_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "value": 1}])

    def test_unknown_member_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_member_name_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, 3: "x"}])

    def test_error_names_the_failing_position(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}])
        self.assertIn("operation 1", str(ctx.exception))


class TestApplyHappyPaths(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/0", "value": 5}]), {"a": [5]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_test_succeeds_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_treats_int_and_float_as_equal(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": 1},
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "replace", "path": "/b", "value": 3},
                {"op": "remove", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"b": 3})

    def test_accepts_patch_operation_objects_and_mixed_input(self) -> None:
        result = apply_patch(
            [],
            (PatchOperation("add", "/-", 1), {"op": "add", "path": "/-", "value": 2}),
        )
        self.assertEqual(result, [1, 2])

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_escaped_keys_address_members(self) -> None:
        result = apply_patch({"a/b": 1, "m~n": 2}, [{"op": "replace", "path": "/a~1b", "value": 3}, {"op": "replace", "path": "/m~0n", "value": 4}])
        self.assertEqual(result, {"a/b": 3, "m~n": 4})

    def test_input_document_and_values_are_not_mutated_or_aliased(self) -> None:
        doc = {"a": [1]}
        value = {"x": [2]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}, {"op": "add", "path": "/b/x/-", "value": 3}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(value, {"x": [2]})
        self.assertEqual(result, {"a": [1], "b": {"x": [2, 3]}})

    def test_huge_integer_round_trips(self) -> None:
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/n", "value": big}]), {"n": big})

    def test_null_value_is_stored(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/n", "value": None}]), {"n": None})


class TestApplyFailuresAndRollback(unittest.TestCase):
    def assertFails(self, doc, ops, index=None) -> JsonPatchError:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, ops)
        if index is not None:
            self.assertEqual(ctx.exception.index, index)
        return ctx.exception

    def test_failed_patch_is_atomic(self) -> None:
        doc = {"a": 1}
        ops = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        self.assertFails(doc, ops, index=1)
        self.assertEqual(doc, {"a": 1})

    def test_failed_test_is_atomic_and_typed(self) -> None:
        doc = [1, 2]
        ops = [
            {"op": "remove", "path": "/0"},
            {"op": "test", "path": "/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, ops)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, [1, 2])

    def test_test_is_a_json_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertFails({"a": False}, [{"op": "test", "path": "/a", "value": 0}])
        self.assertFails({"a": None}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_compares_nested_structures_strictly(self) -> None:
        self.assertFails({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])
        self.assertFails({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"y": 1}}])

    def test_add_to_missing_parent_fails(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}], index=0)

    def test_replace_and_remove_require_existing_member(self) -> None:
        self.assertFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertFails({}, [{"op": "remove", "path": "/a"}])

    def test_array_index_must_be_canonical(self) -> None:
        for bad in ("01", "-1", "x", "1.0", " 1", ""):
            with self.subTest(index=bad):
                self.assertFails([1, 2], [{"op": "replace", "path": "/" + bad, "value": 0}])

    def test_array_index_out_of_range(self) -> None:
        self.assertFails([1], [{"op": "add", "path": "/2", "value": 0}])
        self.assertFails([1], [{"op": "replace", "path": "/1", "value": 0}])
        self.assertFails([1], [{"op": "remove", "path": "/1"}])

    def test_dash_is_not_valid_for_replace_or_remove(self) -> None:
        self.assertFails([1], [{"op": "replace", "path": "/-", "value": 0}])
        self.assertFails([1], [{"op": "remove", "path": "/-"}])

    def test_cannot_descend_into_scalar(self) -> None:
        self.assertFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assertFails({"a": "text"}, [{"op": "test", "path": "/a/0", "value": 0}])

    def test_cannot_remove_root(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_invalid_document_is_rejected(self) -> None:
        for bad in (math.nan, {1: "x"}, (1,), {"a": {"b": object()}}):
            with self.subTest(document=repr(bad)), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_non_sequence_operations_are_rejected(self) -> None:
        for bad in ({"op": "add"}, "add", None, 5):
            with self.subTest(operations=bad), self.assertRaises(JsonPatchError):
                apply_patch({}, bad)

    def test_malformed_record_inside_apply_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [["add", "/a", 1]])

    def test_bad_pointer_is_rejected_before_any_change(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 1}, {"op": "add", "path": "b", "value": 1}])
        self.assertEqual(doc, {"a": 1})


if __name__ == "__main__":
    unittest.main()
