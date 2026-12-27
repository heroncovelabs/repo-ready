import copy
import unittest

from repo_ready.json_patch_engine_d27n2_026 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailedError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
    validate_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        # ~01 must decode to "~1", not "/" (order of unescaping matters).
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    validate_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c~d": "x"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "x")
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "scalar"}
        for bad in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0", "/a/0/b"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, bad)


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_insert_and_append(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]),
                         {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]),
                         {"l": [1, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
                         [1])

    def test_remove_object_member_and_array_item(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]),
                         {"l": [2, 3]})

    def test_remove_missing_target_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_member_item_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]),
                         {"l": [1, 7]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")

    def test_replace_missing_target_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"l": []}, [{"op": "replace", "path": "/l/-", "value": 1}])

    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_array_item(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_onto_itself_is_noop(self) -> None:
        doc = {"l": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/l/1", "path": "/l/1"}]), doc)

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        # Moving a value to its own root-level prefix is also a descendant case.
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])

    def test_copy_member_deep_copies_value(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"]["x"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_success_and_failure(self) -> None:
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "c"}]), doc)
        with self.assertRaises(PatchTestFailedError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "d"}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_numeric_int_float_equal(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_structural_equality(self) -> None:
        apply_patch({"a": {"x": [1, 2]}}, [{"op": "test", "path": "/a", "value": {"x": [1, 2]}}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": {"x": [1, 2]}}, [{"op": "test", "path": "/a", "value": {"x": [2, 1]}}])


class TestAtomicityAndInputs(unittest.TestCase):
    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": True}},
            {"op": "move", "from": "/a/0", "path": "/c"},
        ]
        before_doc = copy.deepcopy(doc)
        before_patch = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [{"b": 2}, {"new": True}], "c": 1})
        self.assertEqual(doc, before_doc)
        self.assertEqual(patch, before_patch)

    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a was replaced with 99
        ]
        with self.assertRaises(PatchTestFailedError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_later_failure_leaves_input_intact(self) -> None:
        doc = {"l": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [
                {"op": "add", "path": "/l/-", "value": 2},
                {"op": "add", "path": "/l/5", "value": 3},
            ])
        self.assertEqual(doc, before)

    def test_result_does_not_alias_added_value(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for bad in ("/l/3", "/l/-1", "/l/01", "/l/1.5", "/l/ 1", "/l/x"):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "add", "path": bad, "value": 0}])

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_required_members_rejected(self) -> None:
        cases = [
            {"op": "add", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
        ]
        for op in cases:
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [op])

    def test_patch_shape_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 5, "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": 5, "path": "/a"}])

    def test_invalid_pointer_in_patch_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~"}])


if __name__ == "__main__":
    unittest.main()
