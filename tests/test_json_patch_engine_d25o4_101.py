import copy
import unittest

from repo_ready.json_patch_engine_d25o4_101 import (
    JsonPatchError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class TestPointerParsing(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_are_split_and_unescaped(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/x"), ["a/b", "m~n", "x"])

    def test_tilde_one_decoded_before_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"a": [{"b/c": 7}, [1, 2]]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 7)
        self.assertEqual(resolve_pointer(doc, "/a/1/1"), 2)
        self.assertEqual(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0", "/a/0/z"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class TestJsonEqual(unittest.TestCase):
    def test_booleans_are_not_numbers(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_numbers_compare_by_value(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, "1"))

    def test_containers_compare_deeply(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal([1], {"0": 1}))


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_shifts_elements(self) -> None:
        patch = [{"op": "add", "path": "/l/1", "value": "x"}]
        self.assertEqual(apply_patch({"l": [1, 2]}, patch), {"l": [1, "x", 2]})

    def test_add_array_end_with_dash_and_with_index_equal_length(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2]})

    def test_add_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [3]}]), [3])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [0]}]), {"a": [0]})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 5}]), {"l": [1, 5]})

    def test_move_member_to_new_key(self) -> None:
        patch = [{"op": "move", "from": "/a", "path": "/b"}]
        self.assertEqual(apply_patch({"a": {"x": 1}}, patch), {"b": {"x": 1}})

    def test_move_within_array(self) -> None:
        patch = [{"op": "move", "from": "/l/0", "path": "/l/2"}]
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, patch), {"l": [2, 3, 1]})

    def test_move_onto_own_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent_of_source(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_test_op_passes_and_returns_document(self) -> None:
        patch = [{"op": "test", "path": "/a", "value": {"k": [1]}}]
        self.assertEqual(apply_patch({"a": {"k": [1.0]}}, patch), {"a": {"k": [1.0]}})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
            {"op": "copy", "from": "/x", "path": "/y"},
        ]
        self.assertEqual(apply_patch({}, patch), {"x": 2, "y": 2})


class TestNoMutation(unittest.TestCase):
    def test_input_document_and_patch_are_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        patch = [
            {"op": "add", "path": "/a/1/c", "value": [3]},
            {"op": "copy", "from": "/a/0", "path": "/d"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)

        result = apply_patch(doc, patch)

        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result, {"a": [1, {"b": 2, "c": [3]}], "d": 1})

    def test_value_from_patch_is_copied_into_result(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_discards_earlier_changes(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        before = copy.deepcopy(doc)

        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

        self.assertEqual(doc, before)

    def test_failure_in_middle_raises_without_result(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}, {"op": "remove", "path": "/nope"}])


class TestMalformedOperations(unittest.TestCase):
    def assert_rejected(self, document, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_patch_must_be_list(self) -> None:
        self.assert_rejected({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self) -> None:
        self.assert_rejected({}, ["add"])

    def test_unknown_operation(self) -> None:
        self.assert_rejected({}, [{"op": "merge", "path": "/a", "value": 1}])
        self.assert_rejected({}, [{"path": "/a", "value": 1}])

    def test_missing_path_or_value_or_from(self) -> None:
        self.assert_rejected({}, [{"op": "add", "value": 1}])
        self.assert_rejected({}, [{"op": "add", "path": "/a"}])
        self.assert_rejected({}, [{"op": "test", "path": "/a"}])
        self.assert_rejected({"a": 1}, [{"op": "copy", "path": "/b"}])
        self.assert_rejected({"a": 1}, [{"op": "move", "from": 3, "path": "/b"}])

    def test_remove_root_rejected(self) -> None:
        self.assert_rejected({"a": 1}, [{"op": "remove", "path": ""}])


class TestIndexAndParentErrors(unittest.TestCase):
    def assert_rejected(self, document, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_index_leading_zero_rejected(self) -> None:
        self.assert_rejected({"l": [1, 2]}, [{"op": "remove", "path": "/l/01"}])

    def test_non_numeric_and_negative_index_rejected(self) -> None:
        for path in ("/l/-1", "/l/x", "/l/ 1", "/l/1.0"):
            with self.subTest(path=path):
                self.assert_rejected({"l": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_index_out_of_range(self) -> None:
        self.assert_rejected({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])
        self.assert_rejected({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 0}])
        self.assert_rejected({"l": []}, [{"op": "remove", "path": "/l/0"}])

    def test_dash_invalid_for_remove_and_replace(self) -> None:
        self.assert_rejected({"l": [1]}, [{"op": "remove", "path": "/l/-"}])
        self.assert_rejected({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])

    def test_missing_parent_rejected(self) -> None:
        self.assert_rejected({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_parent_scalar_rejected(self) -> None:
        self.assert_rejected({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_and_replace_missing_member(self) -> None:
        self.assert_rejected({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_rejected({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_move_and_copy_source_missing(self) -> None:
        self.assert_rejected({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assert_rejected({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])

    def test_move_into_own_descendant_rejected(self) -> None:
        self.assert_rejected({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_rejected({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b"}])

    def test_move_sibling_with_shared_prefix_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_into_own_descendant_is_allowed_when_source_exists(self) -> None:
        result = apply_patch({"a": {"b": 1}}, [{"op": "copy", "from": "/a", "path": "/a/c"}])
        self.assertEqual(result, {"a": {"b": 1, "c": {"b": 1}}})


class TestTestOperation(unittest.TestCase):
    def test_mismatch_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_bool_does_not_match_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_missing_target_raises(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


if __name__ == "__main__":
    unittest.main()
