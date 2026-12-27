import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_113 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerEscapingTests(unittest.TestCase):
    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde_zero_then_one(self):
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("bad~2")

    def test_dangling_tilde_rejected(self):
        with self.assertRaises(JsonPatchError):
            unescape_token("end~")

    def test_escape_token_round_trip(self):
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/x~1y"), ["a", "0", "x/y"])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_pointer_must_be_string(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)


class TraversalTests(unittest.TestCase):
    def test_resolve_dict_and_list(self):
        doc = {"a": [{"b": 7}, "x"], "c/d": 1}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 7)
        self.assertEqual(resolve_pointer(doc, "/a/1"), "x")
        self.assertEqual(resolve_pointer(doc, "/c~1d"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/1/b")
        self.assertEqual(doc, snapshot)

    def test_apply_does_not_mutate_document_or_patch(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": [1]}},
            {"op": "copy", "from": "/b", "path": "/d"},
            {"op": "move", "from": "/a/0", "path": "/e"},
        ]
        doc_snapshot = copy.deepcopy(doc)
        patch_snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_snapshot)
        self.assertEqual(patch, patch_snapshot)
        self.assertEqual(result, {"a": [2, {"new": [1]}], "b": {"c": 3}, "d": {"c": 3}, "e": 1})

    def test_result_does_not_alias_patch_value(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_traverse_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_json_equal_distinguishes_bool_from_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_insert_at_index(self):
        self.assertEqual(
            apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2, 3]},
        )

    def test_add_array_append_with_dash(self):
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_array_at_length_index(self):
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 0}]), {"l": [0, 2]})

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveCopyTests(unittest.TestCase):
    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]),
            {"b": 1},
        )

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_to_same_location_is_noop(self):
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": [1]}, "b": {"x": [1]}},
        )

    def test_copy_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_move_missing_source_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_test_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_not_equal_to_number(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_missing_path_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "remove", "path": "/l/0"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_raises_without_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_error_message_names_failing_operation(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "test", "path": "/a", "value": 2}])
        self.assertIn("operation 1", str(ctx.exception))


class InvalidIndexTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/-1"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"l": [1]}, "/l/x")

    def test_out_of_range_index_rejected_for_remove(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_add_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_dash_rejected_for_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 0}])


class MissingParentTests(unittest.TestCase):
    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_copy_to_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_move_to_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])


class MoveIntoDescendantTests(unittest.TestCase):
    def test_move_into_own_child_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_into_own_array_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [[1]]}, [{"op": "move", "from": "/a", "path": "/a/0/x"}])

    def test_move_sibling_with_shared_prefix_allowed(self):
        # "/ab" is not a descendant of "/a" even though the strings share a prefix.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )


class EdgeErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frob", "path": "/a"}])

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_bad_escape_in_patch_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])

    def test_escaped_key_addressed_through_patch(self):
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]),
            {"a/b~c": 1},
        )


if __name__ == "__main__":
    unittest.main()
