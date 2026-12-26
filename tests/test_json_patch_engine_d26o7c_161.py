import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_161 import (
    JsonPatchError,
    PointerError,
    apply_patch,
    parse_pointer,
    unescape_token,
)


class TestPointerParsing(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_empty_token_from_trailing_slash(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/"), ["a", ""])

    def test_escapes_are_decoded(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])

    def test_invalid_escape_rejected(self) -> None:
        for token in ("~", "~2", "a~", "~~"):
            with self.assertRaises(PointerError):
                unescape_token(token)

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_wrong_types_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)
        with self.assertRaises(TypeError):
            unescape_token(3)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_list_element_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_list_element_at_end_with_dash(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_list_index_one_past_end(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_to_empty_list_at_zero(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_index_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_whole_document_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_list_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]),
            [5, 2],
        )

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_list_end_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)


class TestMoveOperation(unittest.TestCase):
    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]),
            [2, 3, 1],
        )

    def test_move_into_own_descendant_fails(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_onto_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_requires_from(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/b"}])


class TestCopyOperation(unittest.TestCase):
    def test_copy_member_is_independent(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})
        result["b"].append(2)
        self.assertEqual(result["a"], [1])

    def test_copy_missing_source_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


class TestTestOperation(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]),
            doc,
        )

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_booleans_are_not_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_leaves_document_unchanged(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/c", "value": 3},
            {"op": "remove", "path": "/b/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_returns_no_partial_result(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, {"a": [1]})

    def test_input_is_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(result, {"a": {"b": [1, 2]}})

    def test_added_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestArrayIndexValidation(unittest.TestCase):
    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_and_non_numeric_rejected(self) -> None:
        for token in ("-1", "x", "1.0", " 1"):
            with self.assertRaises(PointerError):
                apply_patch([1, 2], [{"op": "add", "path": "/" + token, "value": 0}])

    def test_index_past_end_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 0}])

    def test_dash_not_valid_for_read_or_remove(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(PointerError):
            apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])


class TestPointerTraversal(unittest.TestCase):
    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_scalar_parent_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_escaped_keys_address_members(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a~1b", "value": 1}]), doc)
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/m~0n", "value": 2}]), doc)
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 5}]),
            {"a/b": 5, "m~n": 2},
        )

    def test_empty_string_key_is_valid_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})


class TestMalformedPatches(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, {"op": "add"})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_unknown_operation_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "merge", "path": "", "value": 1}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_add_requires_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_bad_pointer_in_patch_rejected(self) -> None:
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])
