import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_243 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_operations,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "a/b", "/a~", "/a~2", "/~"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParseOperations(unittest.TestCase):
    def test_parses_each_op(self) -> None:
        ops = parse_operations(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "/d", "value": [1]},
            ]
        )
        self.assertEqual(
            ops,
            [
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b"),
                PatchOperation("replace", "/c", None),
                PatchOperation("test", "/d", [1]),
            ],
        )

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_operations([]), [])

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "x", None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_operations(bad)

    def test_malformed_records(self) -> None:
        bad_records = [
            "remove /a",
            {"op": "move", "path": "/a", "value": 1},
            {"path": "/a", "value": 1},
            {"op": 3, "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": 5, "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "remove", "path": "/a", "extra": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": {"k": object()}},
        ]
        for bad in bad_records:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_operations([bad])

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_operations([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]


class TestApplyHappyPaths(unittest.TestCase):
    def test_add_object_member_and_replace_existing(self) -> None:
        doc = {"a": 1}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "replace", "path": "/a", "value": 9}])
        self.assertEqual(result, {"a": 9, "b": 2})

    def test_add_array_insert_and_append(self) -> None:
        doc = {"xs": [1, 3]}
        result = apply_patch(doc, [
            {"op": "add", "path": "/xs/1", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 4},
            {"op": "add", "path": "/xs/0", "value": 0},
        ])
        self.assertEqual(result, {"xs": [0, 1, 2, 3, 4]})

    def test_add_to_empty_array_at_zero_and_dash(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_remove_member_and_element(self) -> None:
        result = apply_patch({"a": 1, "b": [1, 2, 3]}, [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/b/0"},
        ])
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": 7}]), 7)

    def test_test_passes_and_patch_continues(self) -> None:
        result = apply_patch({"a": 1}, [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "add", "path": "/b", "value": True},
        ])
        self.assertEqual(result, {"a": 1, "b": True})

    def test_test_uses_json_equality(self) -> None:
        doc = {"f": 1.0, "t": True, "n": None, "l": [1, {"x": 2}]}
        apply_patch(doc, [{"op": "test", "path": "/f", "value": 1}])
        apply_patch(doc, [{"op": "test", "path": "/l", "value": [1.0, {"x": 2}]}])
        apply_patch(doc, [{"op": "test", "path": "/n", "value": None}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"x": 1}, [{"op": "test", "path": "/x", "value": "1"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"x": [1]}, [{"op": "test", "path": "/x", "value": [1, 2]}])

    def test_escaped_tokens_address_special_keys(self) -> None:
        result = apply_patch({"a/b": 1, "m~n": 2}, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ])
        self.assertEqual(result, {"a/b": 10})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_values_are_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        value["k"].append(2)
        self.assertEqual(result, {"v": {"k": [1]}})


class TestApplyAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_patch_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/v", "value": [1]}]
        snapshot = copy.deepcopy(patch)
        apply_patch({}, patch)
        self.assertEqual(patch, snapshot)

    def test_later_failure_discards_earlier_success(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [
                {"op": "remove", "path": "/a"},
                {"op": "remove", "path": "/missing"},
            ])


class TestApplyErrors(unittest.TestCase):
    def assert_fails(self, doc: object, patch: object) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_remove_missing_member(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_missing_parent(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/x/y", "value": 1}])

    def test_add_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_array_index_out_of_range(self) -> None:
        self.assert_fails([1, 2], [{"op": "add", "path": "/3", "value": 0}])
        self.assert_fails([1, 2], [{"op": "remove", "path": "/2"}])
        self.assert_fails([1, 2], [{"op": "replace", "path": "/2", "value": 0}])
        self.assert_fails([], [{"op": "remove", "path": "/0"}])

    def test_invalid_array_indices(self) -> None:
        for bad in ("-1", "01", "1.0", "x", " 1", ""):
            with self.subTest(bad=bad):
                self.assert_fails([1, 2], [{"op": "remove", "path": "/" + bad}])
        self.assert_fails([1], [{"op": "replace", "path": "/-", "value": 0}])
        self.assert_fails([1], [{"op": "remove", "path": "/-"}])

    def test_cannot_descend_into_scalar(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({"a": "str"}, [{"op": "test", "path": "/a/0", "value": "s"}])

    def test_cannot_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_pointer_in_operation(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_non_json_document_rejected(self) -> None:
        self.assert_fails({"a": object()}, [])
        self.assert_fails({1: "x"}, [])
        self.assert_fails({"a": float("inf")}, [])

    def test_malformed_patch_rejected(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a", "value": 1})
        self.assert_fails({}, [{"op": "noop", "path": "/a"}])



class TestApplyBoundaryCases(unittest.TestCase):
    def test_dash_is_an_ordinary_member_name_on_objects(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/-", "value": 1}]), {"-": 1})

    def test_empty_string_key_is_addressable(self) -> None:
        result = apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}])
        self.assertEqual(result, {"": 2})

    def test_null_member_can_be_removed(self) -> None:
        self.assertEqual(apply_patch({"a": None}, [{"op": "remove", "path": "/a"}]), {})

    def test_add_null_value_to_object(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_remove_only_element_then_add_at_zero(self) -> None:
        result = apply_patch([5], [
            {"op": "remove", "path": "/0"},
            {"op": "add", "path": "/0", "value": 6},
        ])
        self.assertEqual(result, [6])

    def test_remove_last_element_uses_last_valid_index(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_add_at_length_boundary_of_one_item_list(self) -> None:
        self.assertEqual(apply_patch(["a"], [{"op": "add", "path": "/1", "value": "b"}]), ["a", "b"])

    def test_index_with_leading_zero_rejected_even_when_in_range(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/00", "value": 0}])

    def test_bool_inside_list_is_not_equal_to_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"x": [True]}, [{"op": "test", "path": "/x", "value": [1]}])

    def test_number_inside_object_is_not_equal_to_bool(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"x": {"k": 0}}, [{"op": "test", "path": "/x", "value": {"k": False}}])

    def test_test_then_remove_same_element(self) -> None:
        result = apply_patch({"x": [1, 2]}, [
            {"op": "test", "path": "/x/1", "value": 2},
            {"op": "remove", "path": "/x/1"},
        ])
        self.assertEqual(result, {"x": [1]})

    def test_document_usable_after_a_refused_patch(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/5"}])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})

    def test_empty_array_document_with_empty_patch(self) -> None:
        self.assertEqual(apply_patch([], []), [])

    def test_empty_object_remove_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
