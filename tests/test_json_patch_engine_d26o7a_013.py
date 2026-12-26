import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_013 import (
    JSONPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_to_tilde(self):
        self.assertEqual(unescape_token("a~0b"), "a~b")

    def test_unescape_order_tilde1_before_tilde0(self):
        # "~01" must decode to "~1" (not "/"): ~0 -> ~ first would be wrong.
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JSONPatchError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JSONPatchError):
            unescape_token("a~")

    def test_escape_round_trip(self):
        raw = "a/b~c"
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_root_pointer(self):
        self.assertEqual(parse_pointer(""), [])

    def test_parse_requires_leading_slash(self):
        with self.assertRaises(JSONPatchError):
            parse_pointer("foo")

    def test_parse_escaped_key(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_pointer_traversal_with_escaped_key(self):
        doc = {"a/b": {"c~d": 1}}
        out = apply_patch(doc, [{"op": "replace", "path": "/a~1b/c~0d", "value": 2}])
        self.assertEqual(out, {"a/b": {"c~d": 2}})

    def test_traversal_into_list(self):
        doc = {"xs": [{"v": 1}, {"v": 2}]}
        out = apply_patch(doc, [{"op": "replace", "path": "/xs/1/v", "value": 9}])
        self.assertEqual(out, {"xs": [{"v": 1}, {"v": 9}]})

    def test_input_not_mutated(self):
        doc = {"a": {"b": [1, 2]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": {"new": True}},
            {"op": "replace", "path": "/a/b/0", "value": 5},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertEqual(out, {"a": {"b": [5, 2, {"new": True}]}})

    def test_added_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        out["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 3}]),
            {"a": 3},
        )

    def test_add_list_insert_middle(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_list_append_with_dash(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_list_at_length_is_allowed(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
            [1],
        )

    def test_remove_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
            [1, 3],
        )

    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_list_element(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]),
            [9, 2],
        )

    def test_replace_root(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]),
            7,
        )

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_list_element_to_other_list(self):
        self.assertEqual(
            apply_patch(
                {"x": [1, 2], "y": []},
                [{"op": "move", "from": "/x/0", "path": "/y/-"}],
            ),
            {"x": [2], "y": [1]},
        )

    def test_move_onto_same_path_is_noop(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": 1},
        )

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self):
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test_op_passes_on_equal_value(self):
        doc = {"a": {"b": [1, "x", None]}}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a/b", "value": [1, "x", None]}]),
            doc,
        )

    def test_test_op_distinguishes_bool_from_int(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_op_missing_path_fails(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "test", "path": "/nope", "value": 1}])

    def test_multi_operation_sequence(self):
        out = apply_patch(
            {"items": []},
            [
                {"op": "add", "path": "/items/-", "value": "a"},
                {"op": "add", "path": "/items/-", "value": "b"},
                {"op": "move", "from": "/items/0", "path": "/first"},
            ],
        )
        self.assertEqual(out, {"items": ["b"], "first": "a"})


class RollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/list/-", "value": 3},
            # Runs after the replace above, so it sees 99 and fails.
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_failed_test_op_returns_no_partial_result(self):
        doc = {"a": 1}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 3},
        ]
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1})

    def test_failed_move_leaves_source_intact(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, [
                {"op": "remove", "path": "/a/b"},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"b": 1}})


class EdgeErrorTests(unittest.TestCase):
    def assertPatchError(self, doc, patch):
        before = copy.deepcopy(doc)
        with self.assertRaises(JSONPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_leading_zero_index_rejected(self):
        self.assertPatchError([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self):
        self.assertPatchError([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_rejected(self):
        self.assertPatchError([1, 2], [{"op": "remove", "path": "/x"}])

    def test_index_past_end_rejected_for_add(self):
        self.assertPatchError([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_index_past_end_rejected_for_remove(self):
        self.assertPatchError([1], [{"op": "remove", "path": "/1"}])

    def test_dash_rejected_for_remove(self):
        self.assertPatchError([1], [{"op": "remove", "path": "/-"}])

    def test_dash_rejected_for_replace(self):
        self.assertPatchError([1], [{"op": "replace", "path": "/-", "value": 0}])

    def test_dash_rejected_for_traversal(self):
        self.assertPatchError({"a": [1]}, [{"op": "add", "path": "/a/-/x", "value": 0}])

    def test_missing_parent_add_rejected(self):
        self.assertPatchError({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_replace_rejected(self):
        self.assertPatchError({}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_remove_missing_key_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_key_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_traverse_scalar_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_root_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_prefix_into_own_descendant_rejected(self):
        self.assertPatchError(
            {"a": {"b": {}}},
            [{"op": "move", "from": "/a", "path": "/a/b/c"}],
        )

    def test_move_root_into_descendant_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        self.assertEqual(
            apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}]),
            {"ab": {"x": 1}},
        )

    def test_move_missing_source_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])

    def test_copy_missing_source_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])

    def test_unknown_op_rejected(self):
        self.assertPatchError({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_rejected(self):
        self.assertPatchError({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_non_object_operation_rejected(self):
        self.assertPatchError({}, ["add"])

    def test_non_list_patch_rejected(self):
        with self.assertRaises(JSONPatchError):
            apply_patch({}, {"op": "add"})

    def test_invalid_escape_in_path_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_path_without_leading_slash_rejected(self):
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "a"}])


if __name__ == "__main__":
    unittest.main()
