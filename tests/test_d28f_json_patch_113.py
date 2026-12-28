import copy
import unittest

from repo_ready.d28f_json_patch_113 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_operations,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a"), ["a"])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_escapes_are_decoded(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_member_name(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_non_string(self) -> None:
        for pointer in (None, 3, ["/a"]):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_tilde_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)


class TestParseOperations(unittest.TestCase):
    def test_valid_operations(self) -> None:
        ops = parse_operations([
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
            {"op": "replace", "path": "/c", "value": None},
            {"op": "test", "path": "/d", "value": [1]},
        ])
        self.assertEqual(
            ops,
            [
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b", None),
                PatchOperation("replace", "/c", None),
                PatchOperation("test", "/d", [1]),
            ],
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_operations([]), [])

    def test_rejects_non_list_patch(self) -> None:
        for patch in ({"op": "add"}, "add", None, 5):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_operations(patch)

    def test_rejects_non_object_entries(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations([["add", "/a"]])

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_operations([{"op": op, "path": "/a", "value": 1}])

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations([{"op": "remove", "path": 3}])

    def test_rejects_malformed_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations([{"op": "remove", "path": "a"}])

    def test_value_required_for_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_operations([{"op": op, "path": "/a"}])

    def test_rejects_unexpected_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_operations([{"op": "remove", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            parse_operations([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_element_at_index(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_at_end_with_dash(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_at_length_index(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])

    def test_add_into_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_nested(self) -> None:
        result = apply_patch({"a": {"b": []}}, [{"op": "add", "path": "/a/b/-", "value": {"c": 1}}])
        self.assertEqual(result, {"a": {"b": [{"c": 1}]}})

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
                         {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]),
                         [5, 2])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        doc = {"a": [1, {"b": True}]}
        result = apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": True}]}])
        self.assertEqual(result, doc)

    def test_failing_test_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_distinguishes_string_from_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": "ab"}, [{"op": "test", "path": "/a", "value": ["a", "b"]}])

    def test_test_numeric_equality(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
                         {"a": 1})

    def test_test_object_key_sets_must_match(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_test_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "test", "path": "/1", "value": 2}]), [1, 2])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_dash_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])

    def test_test_bool_inside_list_and_object_not_equal_to_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [True]}, [{"op": "test", "path": "/a", "value": [1]}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"k": 0}}, [{"op": "test", "path": "/a", "value": {"k": False}}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "", "value": []}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": {"nested": []}},
            {"op": "replace", "path": "/list/0", "value": 9},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_last_operation_discards_earlier_changes(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/x", "value": 1},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_values_are_copied_not_shared(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_malformed_patch_raises_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 1}, {"op": "bogus", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})


class TestEdgeCases(unittest.TestCase):
    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_escaped_keys_address_members(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1},
                                  {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})

    def test_empty_string_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 5}]), {"": 5})

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_index_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 5}, [{"op": "replace", "path": "/a/0", "value": 1}])

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch([], [
            {"op": "add", "path": "/-", "value": "x"},
            {"op": "add", "path": "/-", "value": "y"},
            {"op": "remove", "path": "/0"},
        ])
        self.assertEqual(result, ["y"])

    def test_deterministic_result(self) -> None:
        patch = [{"op": "add", "path": "/z", "value": 1}, {"op": "add", "path": "/a", "value": 2}]
        self.assertEqual(apply_patch({}, patch), apply_patch({}, patch))


if __name__ == "__main__":
    unittest.main()
