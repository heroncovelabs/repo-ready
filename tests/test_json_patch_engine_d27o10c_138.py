import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_138 import (
    JsonPointerError,
    PatchError,
    apply_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_bad_escape_rejected(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.assertRaises(JsonPointerError):
                parse_pointer(bad)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestOperations(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_inserts_into_list(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move_member(self) -> None:
        result = apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}])
        self.assertEqual(result, {"a": {}, "b": {"y": 1}})

    def test_move_onto_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_member(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": [1], "b": [1]})

    def test_copy_is_deep(self) -> None:
        result = apply_patch({"a": [1]}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_test_passes(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]),
                         {"a": [1, {"b": None}]})

    def test_test_failure_raises(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_does_not_equal_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestEscapingAndTraversal(unittest.TestCase):
    def test_escaped_keys_address_members(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_nested_list_traversal(self) -> None:
        doc = {"a": [{"b": [1, 2]}]}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0/b/1", "value": 9}]),
                         {"a": [{"b": [1, 9]}]})

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": {"c": 3}},
            {"op": "replace", "path": "/a/1/b", "value": 5},
            {"op": "remove", "path": "/a/0"},
        ]
        patch_snapshot = copy.deepcopy(patch)
        apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestErrors(unittest.TestCase):
    def assert_patch_error(self, doc: object, patch: list) -> None:
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)

    def test_patch_must_be_list(self) -> None:
        self.assert_patch_error({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self) -> None:
        self.assert_patch_error({}, ["add"])

    def test_unknown_op(self) -> None:
        self.assert_patch_error({}, [{"op": "frob", "path": ""}])

    def test_missing_path(self) -> None:
        self.assert_patch_error({}, [{"op": "remove"}])

    def test_missing_value(self) -> None:
        self.assert_patch_error({}, [{"op": "add", "path": "/a"}])

    def test_missing_from(self) -> None:
        self.assert_patch_error({}, [{"op": "copy", "path": "/a"}])

    def test_invalid_pointer_is_patch_error(self) -> None:
        self.assert_patch_error({}, [{"op": "add", "path": "a", "value": 1}])

    def test_array_index_leading_zero_rejected(self) -> None:
        self.assert_patch_error([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_array_index_non_numeric_rejected(self) -> None:
        self.assert_patch_error([1], [{"op": "add", "path": "/x", "value": 0}])

    def test_array_index_out_of_range(self) -> None:
        self.assert_patch_error([1], [{"op": "add", "path": "/2", "value": 0}])
        self.assert_patch_error([1], [{"op": "remove", "path": "/1"}])

    def test_dash_not_allowed_for_remove_or_replace(self) -> None:
        self.assert_patch_error([1], [{"op": "remove", "path": "/-"}])
        self.assert_patch_error([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_patch_error({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_member(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_traverse_through_scalar(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_whole_document(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_missing_source(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_patch_error({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_copy_missing_source(self) -> None:
        self.assert_patch_error({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_returns_nothing_partial(self) -> None:
        doc = {"a": [1]}
        patch = [
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": [1]})

    def test_successful_test_op_keeps_result(self) -> None:
        result = apply_patch({"a": 1}, [
            {"op": "test", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
        ])
        self.assertEqual(result, {"a": 2})


class TestEdgeCases(unittest.TestCase):
    def test_move_list_item_to_later_index_accounts_for_shift(self) -> None:
        result = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
        self.assertEqual(result, [2, 3, 1])

    def test_move_root_into_descendant_rejected(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "", "path": "/a/x"}])
        self.assertEqual(doc, {"a": 1})

    def test_sibling_sharing_text_prefix_is_not_descendant(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_failed_move_rolls_back(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a/b", "value": 2},
            {"op": "move", "from": "/a", "path": "/a/c/d"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_dash_is_literal_key_in_dict(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/-", "value": 1}]), {"-": 1})

    def test_add_at_index_equal_to_length(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])

    def test_replace_last_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_remove_last_list_item(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/1"}]), [1])

    def test_test_op_on_list_dash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])

    def test_null_value_matches_null(self) -> None:
        self.assertEqual(apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}]), {"a": None})

    def test_empty_string_key_is_addressable(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 7}]), {"": 7})

    def test_nested_bool_not_equal_to_nested_int(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": [True]}, [{"op": "test", "path": "/a", "value": [1]}])


if __name__ == "__main__":
    unittest.main()
