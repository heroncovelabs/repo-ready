import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_211 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_tilde_one_before_tilde_zero_order(self):
        # "~01" must decode to "~1" (escaped tilde followed by '1'), not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        raw = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("a~")

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a/b": [{"c~d": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/c~0d"), 7)

    def test_resolve_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_traverse_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, 2]}
        before = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0")
        self.assertEqual(doc, before)


class ApplyNoMutationTests(unittest.TestCase):
    def test_input_document_and_patch_unchanged(self):
        doc = {"a": {"b": [1, {"c": 2}]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"d": [3]}},
            {"op": "replace", "path": "/a/b/0", "value": 9},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(result, {"a": {"b": [9, {"c": 2}, {"d": [3]}]}})

    def test_result_does_not_alias_input(self):
        doc = {"a": {"x": 1}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"] = 99
        self.assertEqual(doc, {"a": {"x": 1}})
        self.assertEqual(result["a"], {"x": 1})


class AddTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_list_insert_at_index(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_list_index_equal_to_length_allowed(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [5]}]), [5])

    def test_add_value_is_copied(self):
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_replace_list_element(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2]
        )

    def test_replace_root(self):
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])


class MoveTests(unittest.TestCase):
    def test_move_dict_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_into_nested_list_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "move", "from": "/a", "path": "/a/0/x"}])

    def test_move_sibling_with_shared_name_prefix_allowed(self):
        # "/ab" is not a descendant of "/a".
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/nope", "path": "/x"}])


class CopyTests(unittest.TestCase):
    def test_copy_dict_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a/x", "path": "/b"}]),
            {"a": {"x": 1}, "b": 1},
        )

    def test_copy_produces_independent_value(self):
        result = apply_patch(
            {"a": [1]},
            [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc
        )

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/a", "value": 10},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.op_index, 3)
        self.assertEqual(doc, before)

    def test_failure_in_middle_op_rolls_back(self):
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a/0", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(ctx.exception.op_index, 1)
        self.assertEqual(doc, {"a": [1]})

    def test_no_partial_result_returned(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "bogus", "path": "/"}])


class EdgeErrorTests(unittest.TestCase):
    def test_index_leading_zero_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/x"}])

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])

    def test_dash_invalid_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_missing_parent_rejected_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_under_scalar_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_operation_not_object_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_not_list_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_invalid_escape_in_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
