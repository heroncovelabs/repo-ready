import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_149 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
    validate_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_tilde1_unescapes_to_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(resolve_pointer({"a/b": 7}, "/a~1b"), 7)

    def test_tilde0_unescapes_to_tilde(self) -> None:
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(resolve_pointer({"m~n": 8}, "/m~0n"), 8)

    def test_unescape_order_tilde01_is_tilde1_not_slash(self) -> None:
        # "~01" must decode to "~1" (escaped tilde followed by literal '1').
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_is_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            validate_pointer("/a~2b")
        with self.assertRaises(JsonPointerError):
            validate_pointer("/trailing~")

    def test_pointer_without_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            validate_pointer("a/b")

    def test_non_string_pointer_is_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            validate_pointer(None)  # type: ignore[arg-type]

    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"x": [{"y": "deep"}, {"y": "second"}]}
        self.assertEqual(resolve_pointer(doc, "/x/1/y"), "second")

    def test_resolve_missing_key_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_into_scalar_raises(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, snapshot)


class ApplyDoesNotMutateTests(unittest.TestCase):
    def test_input_document_and_patch_are_untouched(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "remove", "path": "/a/b/0"},
            {"op": "copy", "from": "/a", "path": "/c"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result, {"a": {"b": [2, 3]}, "c": {"b": [2, 3]}})

    def test_copied_value_is_independent_of_source(self) -> None:
        doc = {"a": {"n": 1}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["n"] = 99
        self.assertEqual(result["a"]["n"], 1)
        self.assertEqual(doc, {"a": {"n": 1}})


class AddTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"k": 1}, [{"op": "add", "path": "/k", "value": 2}]), {"k": 2}
        )

    def test_add_inserts_into_array_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_appends_with_dash(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_at_array_length_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_missing_value_member_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/k"}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_key_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/zz"}])

    def test_remove_root_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2]
        )

    def test_replace_missing_key_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 0}]), 0)


class MoveTests(unittest.TestCase):
    def test_move_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]), [2, 3, 1]
        )

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_prefix_into_own_descendant_is_error(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_array_element_into_its_own_child_is_error(self) -> None:
        # Without the descendant check, removing /0 shifts the old /1 into
        # position 0 and the add would silently succeed on the wrong element.
        doc = [{"n": 1}, {"m": 2}]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/0", "path": "/0/k"}])
        self.assertEqual(doc, [{"n": 1}, {"m": 2}])

    def test_move_into_similar_but_not_descendant_is_allowed(self) -> None:
        # "/ab" is not a descendant of "/a" even though it shares a string prefix.
        doc = {"a": 1, "x": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/x/ab"}]),
            {"x": {"ab": 1}},
        )


class CopyTests(unittest.TestCase):
    def test_copy_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_into_array(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "copy", "from": "/0", "path": "/1"}]), [1, 1, 3]
        )

    def test_copy_missing_source_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_json_equal_nested_and_type_strict(self) -> None:
        self.assertTrue(json_equal({"a": [1.0]}, {"a": [1]}))
        self.assertFalse(json_equal({"a": "1"}, {"a": 1}))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))

    def test_test_missing_path_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 999},  # fails
            {"op": "remove", "path": "/list/0"},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_yields_no_partial_result(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_error_message_names_failing_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/nope"},
            ])
        self.assertIn("operation 1", str(ctx.exception))


class ArrayIndexTests(unittest.TestCase):
    def test_leading_zero_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/x"}])

    def test_index_past_end_is_rejected_for_add(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_index_at_length_is_rejected_for_remove_and_replace(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_dash_is_not_traversable(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-", "value": 1}])

    def test_index_zero_is_valid(self) -> None:
        self.assertEqual(apply_patch([5], [{"op": "replace", "path": "/0", "value": 6}]), [6])


class MissingParentTests(unittest.TestCase):
    def test_add_with_missing_parent_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_with_missing_array_parent_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/5/b", "value": 1}])

    def test_add_into_scalar_parent_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class EscapingPatchTests(unittest.TestCase):
    def test_add_with_escaped_key_in_patch(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )


class OperationValidationTests(unittest.TestCase):
    def test_unknown_op_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_op_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_copy_and_move_require_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/b"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/b"}])

    def test_path_must_be_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_invalid_pointer_in_patch_is_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


if __name__ == "__main__":
    unittest.main()
