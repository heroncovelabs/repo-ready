import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_176 import PatchError, apply_patch, parse_pointer


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ["a/b", "c~d", "~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//x"), ["", "x"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.assertRaises(PatchError, msg=pointer):
                parse_pointer(pointer)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_element_at_index_inserts(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_end_with_index_equal_to_length(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_past_end_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_add_into_scalar_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_array_end_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


class TestMoveAndCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_array_element(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_copy_member_duplicates_value(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_result_is_independent_of_source(self) -> None:
        result = apply_patch({"a": [1]}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]), {"a": [1, 2]})

    def test_failing_test_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_booleans_do_not_equal_numbers(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_and_float_compare_equal(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_nested_comparison_is_structural(self) -> None:
        apply_patch({"a": {"k": [1, None]}}, [{"op": "test", "path": "/a", "value": {"k": [1, None]}}])
        with self.assertRaises(PatchError):
            apply_patch({"a": {"k": [1]}}, [{"op": "test", "path": "/a", "value": {"k": [1, 2]}}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "add", "path": "/c", "value": 3},
        ]

        with self.assertRaises(PatchError):
            apply_patch(document, patch)

        self.assertEqual(document, original)

    def test_failed_later_move_leaves_input_untouched(self) -> None:
        document = {"a": {"x": 1}}
        with self.assertRaises(PatchError):
            apply_patch(document, [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "move", "from": "/a/missing", "path": "/z"},
            ])
        self.assertEqual(document, {"a": {"x": 1}})

    def test_input_patch_and_document_not_mutated_on_success(self) -> None:
        document = {"a": [1]}
        patch = [{"op": "add", "path": "/a/-", "value": {"k": 1}}]
        frozen = copy.deepcopy(patch)

        result = apply_patch(document, patch)

        self.assertEqual(result, {"a": [1, {"k": 1}]})
        self.assertEqual(document, {"a": [1]})
        self.assertEqual(patch, frozen)

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)


class TestEscapingInPatches(unittest.TestCase):
    def test_escaped_keys_address_members(self) -> None:
        document = {"a/b": 1, "c~d": 2}
        result = apply_patch(document, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/c~0d", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "c~d": 20})

    def test_bad_escape_in_patch_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~"}])


class TestEdgeErrors(unittest.TestCase):
    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self) -> None:
        for token in ("x", "-1", "1.0", " 1"):
            with self.assertRaises(PatchError, msg=token):
                apply_patch([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])

    def test_dash_is_not_a_valid_index_for_remove(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_value_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_error_names_failing_operation_index(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/zz"},
            ])
        self.assertIn("operation 1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
