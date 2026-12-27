import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_199 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    format_pointer,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_tilde_zero_unescapes_to_tilde(self) -> None:
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_tilde_one_decoded_before_tilde_zero(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_escape_round_trip(self) -> None:
        for raw in ["a/b", "m~n", "~1", "x/~0/y", ""]:
            self.assertEqual(unescape_token(escape_token(raw)), raw)
        self.assertEqual(format_pointer(["a/b", "m~n"]), "/a~1b/m~0n")

    def test_bad_tilde_escape_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            unescape_token("a~2b")
        with self.assertRaises(JsonPatchError):
            unescape_token("trailing~")

    def test_pointer_without_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c~d": "deep"}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/c~0d"), "deep")
        self.assertEqual(resolve_pointer(doc, "/a~1b/0"), 10)

    def test_resolve_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_traverse_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class InputImmutabilityTests(unittest.TestCase):
    def test_document_and_patch_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}], "c": {"d": [3]}}
        patch = [
            {"op": "add", "path": "/a/1/x", "value": {"nested": [1]}},
            {"op": "move", "from": "/c/d", "path": "/e"},
            {"op": "copy", "from": "/a", "path": "/f"},
            {"op": "remove", "path": "/a/0"},
        ]
        doc_before = copy.deepcopy(doc)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        self.assertIsNot(result, doc)

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"k": [1]}
        patch = [
            {"op": "add", "path": "/x", "value": value},
            {"op": "add", "path": "/x/k/-", "value": 2},
        ]
        result = apply_patch({}, patch)
        self.assertEqual(result, {"x": {"k": [1, 2]}})
        self.assertEqual(value, {"k": [1]})


class AddTests(unittest.TestCase):
    def test_add_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_replaces_existing_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_list_inserts_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2, 3])

    def test_add_list_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
                         [1, 2])

    def test_add_list_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
                         [1, 2])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [7]}]),
                         [7])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 1}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_list_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]),
                         [2, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})

    def test_replace_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]),
                         [1, 9])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]),
                         "x")

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_list_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class MoveTests(unittest.TestCase):
    def test_move_dict_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": {}}, [{"op": "move", "from": "/a", "path": "/b/c"}]),
            {"b": {"c": 1}},
        )

    def test_move_list_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]),
            [2, 3, 1],
        )

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
                         {"a": 1})

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_prefix_into_descendant_leaves_input_intact(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/x"}])
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/nope", "path": "/x"}])

    def test_move_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])


class CopyTests(unittest.TestCase):
    def test_copy_dict_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self) -> None:
        result = apply_patch(
            {"a": [1]},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": [1], "b": [1, 2]})

    def test_copy_missing_source_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_copy_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]),
            doc,
        )

    def test_test_fails_on_different_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_distinguishes_string_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
            {"op": "add", "path": "/never", "value": True},
        ]
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_mid_patch_returns_no_partial_result(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])

    def test_successful_test_op_allows_later_ops(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "replace", "path": "/a", "value": 2},
            ]),
            {"a": 2},
        )

    def test_error_message_names_failing_operation(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/zzz"},
            ])
        self.assertIn("operation 1", str(ctx.exception))


class ArrayIndexTests(unittest.TestCase):
    def _fails(self, doc, path: str) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": path, "value": 0}])

    def test_negative_index_rejected(self) -> None:
        self._fails([1, 2], "/-1")

    def test_leading_zero_index_rejected(self) -> None:
        self._fails([1, 2], "/01")

    def test_non_numeric_index_rejected(self) -> None:
        self._fails([1, 2], "/x")

    def test_plus_sign_index_rejected(self) -> None:
        self._fails([1, 2], "/+1")

    def test_index_out_of_range_rejected(self) -> None:
        self._fails([1, 2], "/2")

    def test_dash_not_allowed_for_replace(self) -> None:
        self._fails([1, 2], "/-")

    def test_dash_not_allowed_in_traversal(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a/-", "value": 1}])

    def test_zero_index_is_valid(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]),
                         [0, 2])


class MalformedPatchTests(unittest.TestCase):
    def test_unknown_op_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "path": "/a"}])

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_invalid_pointer_in_operation_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_bad_escape_in_operation_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])


class EscapingIntegrationTests(unittest.TestCase):
    def test_operations_address_escaped_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_literal_key_with_tilde_one_is_not_slash(self) -> None:
        doc = {"~1": "tilde-one", "/": "slash"}
        self.assertEqual(resolve_pointer(doc, "/~01"), "tilde-one")
        self.assertEqual(resolve_pointer(doc, "/~1"), "slash")


if __name__ == "__main__":
    unittest.main()
