import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_076 import JsonPatchError, apply_patch, parse_pointer


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split_on_slash(self) -> None:
        self.assertEqual(parse_pointer("/a/b/0"), ["a", "b", "0"])

    def test_escapes_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_pointer_without_leading_slash_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.assertRaises(JsonPatchError, msg=bad):
                parse_pointer(bad)

    def test_non_string_pointer_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_inserts_into_list(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_appends_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_at_list_length_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_index_past_end_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_missing_parent_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x"}])


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_dash_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_whole_document_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_out_of_range_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestMoveCopy(unittest.TestCase):
    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_within_list(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_into_own_descendant_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/nope", "path": "/x"}])

    def test_copy_member_is_independent(self) -> None:
        source = {"a": {"x": [1]}}
        result = apply_patch(source, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/x"}])


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]), {"a": [1, 2]})

    def test_failing_test_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_booleans_do_not_equal_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_numbers_compare_by_value(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]

        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

        self.assertEqual(document, snapshot)

    def test_failure_in_last_op_leaves_input_unchanged(self) -> None:
        document = {"a": [1]}
        patch = [{"op": "replace", "path": "/a/0", "value": 5}, {"op": "remove", "path": "/missing"}]

        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

        self.assertEqual(document, {"a": [1]})


class TestInputsNotMutated(unittest.TestCase):
    def test_patch_and_document_are_not_mutated(self) -> None:
        document = {"a": {"b": [1, 2]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"new": True}},
            {"op": "copy", "from": "/a", "path": "/c"},
        ]
        doc_snapshot = copy.deepcopy(document)
        patch_snapshot = copy.deepcopy(patch)

        result = apply_patch(document, patch)

        self.assertEqual(document, doc_snapshot)
        self.assertEqual(patch, patch_snapshot)
        self.assertEqual(
            result,
            {"a": {"b": [1, 2, {"new": True}]}, "c": {"b": [1, 2, {"new": True}]}},
        )


class TestEscapingInPatches(unittest.TestCase):
    def test_slash_and_tilde_keys_are_addressed(self) -> None:
        document = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            document,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "replace", "path": "/m~0n", "value": 20},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_invalid_escape_in_patch_path_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~"}])


class TestEdgeErrors(unittest.TestCase):
    def test_leading_zero_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_non_numeric_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/x", "value": 0}])

    def test_negative_index_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/-1"}])

    def test_descending_into_scalar_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_unknown_op_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_path_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_missing_from_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)


if __name__ == "__main__":
    unittest.main()
