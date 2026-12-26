import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_137 import (
    PatchError,
    PointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_decodes_to_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_tilde_zero_decodes_to_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_tilde_zero_one_order_is_respected(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self):
        token = "a/b~c~1"
        self.assertEqual(unescape_token(escape_token(token)), token)

    def test_invalid_escape_rejected(self):
        with self.assertRaises(PointerError):
            unescape_token("a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a/b": [10, {"c~d": 7}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), 7)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_rejects_leading_zero_index(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_rejects_negative_index(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": [1, 2]}, "/a/-1")

    def test_resolve_rejects_out_of_range_index(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": [1, 2]}, "/a/2")

    def test_resolve_rejects_traversing_scalar(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_resolve_missing_member(self):
        with self.assertRaises(PatchError):
            resolve_pointer({"a": 1}, "/b")


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_inserts_into_list(self):
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])

    def test_add_dash_appends_to_list(self):
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
                         [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
                         [1])

    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_list_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
                         [1, 3])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_element(self):
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]),
                         [0, 2])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}},
                        [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}})

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]),
            [2, 3, 1])

    def test_move_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_to_sibling_prefix_name_is_allowed(self):
        # "/ab" is not a descendant of "/a" even though it shares characters.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1})

    def test_move_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/z", "path": "/b"}])

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": [1]}, "b": {"x": [1]}})

    def test_copy_is_deep(self):
        result = apply_patch({"a": {"x": [1]}},
                             [{"op": "copy", "from": "/a", "path": "/b"},
                              {"op": "add", "path": "/b/x/-", "value": 2}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_missing_source_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_test_op_passes(self):
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]),
                         doc)

    def test_test_op_fails_on_value_mismatch(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_op_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_distinguishes_null_from_false(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_missing_path_fails(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class AtomicityAndInputTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "b": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/b/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},  # fails: a is 1
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_op_after_successful_ops_raises_without_result(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/zzz"},
            ])

    def test_input_document_not_mutated_on_success(self):
        doc = {"a": {"b": [1, 2]}}
        before = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "move", "from": "/a/b/0", "path": "/c"},
        ])
        self.assertEqual(doc, before)
        self.assertEqual(result, {"a": {"b": [2, 3]}, "c": 1})

    def test_patch_value_not_aliased_into_result(self):
        value = {"x": [1]}
        patch = [{"op": "add", "path": "/a", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(patch[0]["value"], {"x": [1]})

    def test_patch_not_mutated(self):
        patch = [{"op": "add", "path": "/a", "value": [1]},
                 {"op": "add", "path": "/a/-", "value": 2}]
        before = copy.deepcopy(patch)
        apply_patch({}, patch)
        self.assertEqual(patch, before)


class EdgeErrorTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "upsert", "path": "/a", "value": 1}])

    def test_missing_op_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])

    def test_missing_value_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_non_string_path_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": 3, "value": 1}])

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/5", "value": 2}])

    def test_add_negative_index_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/-1", "value": 2}])

    def test_add_non_numeric_index_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/x", "value": 2}])

    def test_missing_parent_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_escaped_key_add_and_remove(self):
        doc = {}
        doc = apply_patch(doc, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(doc, {"a/b~c": 1})
        doc = apply_patch(doc, [{"op": "remove", "path": "/a~1b~0c"}])
        self.assertEqual(doc, {})


if __name__ == "__main__":
    unittest.main()
