import copy
import unittest

from repo_ready.json_patch_engine_d25o2_088 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
)


class TestPointerParsing(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b/0"), ["a", "b", "0"])

    def test_tilde_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~0~1"), ["~/"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//a"), ["", "a"])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~", "/~~1"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPointerError):
                parse_pointer(bad)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_pointer_error_is_patch_error(self) -> None:
        self.assertTrue(issubclass(JsonPointerError, JsonPatchError))


class TestAdd(unittest.TestCase):
    def test_add_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_element_inserts(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}]), {"l": [1, 9, 2, 3]})

    def test_add_list_end_with_dash_and_index_length(self) -> None:
        doc = {"l": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 3}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 3}]), {"l": [1, 2, 3]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_add_invalid_index_tokens_rejected(self) -> None:
        for token in ("01", "-1", "x", "1.0", " 1"):
            with self.subTest(token=token), self.assertRaises(JsonPatchError):
                apply_patch({"l": [1]}, [{"op": "add", "path": f"/l/{token}", "value": 1}])

    def test_add_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]), {"l": [1, 7]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


class TestMove(unittest.TestCase):
    def test_move_dict_member(self) -> None:
        result = apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}])
        self.assertEqual(result, {"a": {}, "b": 1})

    def test_move_list_element(self) -> None:
        result = apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/2"}])
        self.assertEqual(result, {"l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_from_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])


class TestCopy(unittest.TestCase):
    def test_copy_member(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_into_own_descendant_copies_pre_copy_value(self) -> None:
        result = apply_patch({"a": {}}, [{"op": "copy", "from": "/a", "path": "/a/b"}])
        self.assertEqual(result, {"a": {"b": {}}})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTest(unittest.TestCase):
    def test_test_passes_returns_document(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_failure_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_whole_document(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_number_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_missing_target_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_later_op_discards_earlier_changes(self) -> None:
        doc = {"a": {"x": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a/x", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"x": 1}})

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        patch = [{"op": "add", "path": "/a/-", "value": {"k": 1}}]
        snapshot = copy.deepcopy(doc)
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(result, {"a": [1, 2, {"k": 1}]})
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)


class TestEscapingInPatches(unittest.TestCase):
    def test_slash_and_tilde_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})


class TestPatchValidation(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "inc", "path": "/a"}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_invalid_pointer_in_operation_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
