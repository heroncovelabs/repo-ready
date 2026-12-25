import unittest

from repo_ready.json_patch_engine_d25o4_125 import PatchError, apply_patch, parse_pointer


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split_on_slash(self) -> None:
        self.assertEqual(parse_pointer("/a/b/0"), ["a", "b", "0"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_escape_tilde_one_decodes_to_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_escape_tilde_zero_decodes_to_tilde(self) -> None:
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_escapes_are_decoded_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/c~0d~1e"), ["c~d/e"])

    def test_pointer_without_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(PatchError):
                    parse_pointer(bad)

    def test_non_string_pointer_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer(None)


class TestAdd(unittest.TestCase):
    def test_add_new_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_inserts_into_list(self) -> None:
        result = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_at_end_index_of_list(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_dash_appends_to_list(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]), [7])

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0", "value": True}])
        self.assertEqual(result, {"a/b~": True})

    def test_add_index_past_end_is_rejected(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])
        self.assertEqual(ctx.exception.index, 0)

    def test_add_missing_parent_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_missing_value_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])


class TestRemove(unittest.TestCase):
    def test_remove_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_index_out_of_range_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_last_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_index_past_end_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMove(unittest.TestCase):
    def test_move_dict_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"b": 1})

    def test_move_list_item(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_onto_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": [1]})

    def test_move_into_own_descendant_is_rejected(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(ctx.exception.index, 0)

    def test_move_missing_source_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_move_missing_from_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


class TestCopy(unittest.TestCase):
    def test_copy_dict_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": 1, "b": 1})

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes_and_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_mismatch_is_rejected(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_boolean_is_not_equal_to_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_integer_and_float_equal_values_match(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_nested_object_key_sets_must_match(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_test_missing_path_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_discards_earlier_changes(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(document, {"a": 1, "list": [1, 2]})

    def test_failing_later_operation_leaves_input_unchanged(self) -> None:
        document = {"items": [{"n": 1}]}
        patch = [
            {"op": "replace", "path": "/items/0/n", "value": 5},
            {"op": "move", "from": "/items", "path": "/items/0/inner"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(document, patch)
        self.assertEqual(document, {"items": [{"n": 1}]})

    def test_successful_patch_does_not_mutate_input(self) -> None:
        document = {"a": {"b": [1]}}
        result = apply_patch(document, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(result, {"a": {"b": [1, 2]}})
        self.assertEqual(document, {"a": {"b": [1]}})

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_leading_zero_index_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/x", "value": 0}])

    def test_negative_index_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_dash_is_rejected_outside_add(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_unknown_op_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_missing_path_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_non_string_path_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "remove", "path": 3}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
