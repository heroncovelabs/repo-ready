import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_061 import (
    JsonPatchError,
    PatchOperationError,
    PatchTestFailed,
    PointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_tilde_one_unescapes_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_tilde_zero_unescapes_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_tilde_one_before_tilde_zero_order(self):
        # "~01" must decode to "~1" (not "/"), per RFC 6901 ordering.
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_pointer_without_leading_slash_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer("/a~")

    def test_non_string_pointer_rejected(self):
        with self.assertRaises(PointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_dict_and_list(self):
        doc = {"a": [{"b": 1}, {"c~d/e": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/c~0d~1e"), 2)

    def test_resolve_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1]}, "/a/1")

    def test_resolve_leading_zero_index_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1, 2]}, "/a/01")

    def test_resolve_negative_index_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1, 2]}, "/a/-1")

    def test_resolve_dash_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": [1, 2]}, "/a/-")

    def test_traverse_scalar_rejected(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonEqualTests(unittest.TestCase):
    def test_bool_not_equal_to_int(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))

    def test_int_equals_float(self):
        self.assertTrue(json_equal(1, 1.0))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))

    def test_null_not_equal_to_false_or_zero(self):
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal(None, 0))


class AddTests(unittest.TestCase):
    def test_add_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_list_inserts_at_index(self):
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})

    def test_add_list_end_with_index_equal_to_length(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2]})

    def test_add_list_dash_appends(self):
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]), {"l": [1, 2]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_list_index_past_end_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 2}])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_add_leading_zero_index_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/00", "value": 2}])


class RemoveTests(unittest.TestCase):
    def test_remove_dict_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element_shifts(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_index_out_of_range_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_dash_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_dict_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_list_element_does_not_insert(self):
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "replace", "path": "/l/1", "value": 9}]), {"l": [1, 9, 3]})

    def test_replace_missing_target_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 5}])

    def test_replace_list_index_past_end_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 5}])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class MoveTests(unittest.TestCase):
    def test_move_dict_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_list_element(self):
        self.assertEqual(
            apply_patch({"l": [1, 2, 3]}, [{"op": "move", "from": "/l/0", "path": "/l/-"}]),
            {"l": [2, 3, 1]},
        )

    def test_move_onto_same_path_is_noop(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_missing_source_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])

    def test_move_prefix_into_own_descendant_rejected(self):
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_prefix_into_deeper_descendant_rejected(self):
        doc = {"a": {"b": {"c": 1}}}
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/x"}])

    def test_move_sibling_with_shared_string_prefix_allowed(self):
        # "/ab" is not a descendant of "/a" -- token-wise comparison, not string-wise.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1}
        )

    def test_move_missing_from_field_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


class CopyTests(unittest.TestCase):
    def test_copy_dict_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": {"x": 1}, "b": {"x": 1}},
        )

    def test_copy_is_deep(self):
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_copy_missing_source_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_missing_parent_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self):
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_fails_on_unequal_value(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(PointerError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_test_missing_value_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a"}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_mid_patch_returns_no_partial_result(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_input_document_not_mutated_on_success(self):
        doc = {"a": {"b": [1, 2]}}
        original = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "move", "from": "/a/b/0", "path": "/c"},
            {"op": "copy", "from": "/a", "path": "/d"},
        ])
        self.assertEqual(doc, original)
        self.assertEqual(result, {"a": {"b": [2, 3]}, "c": 1, "d": {"b": [2, 3]}})

    def test_result_does_not_alias_input(self):
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        result["c"]["b"] = 99
        self.assertEqual(doc, {"a": {"b": 1}})


class ValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]

    def test_operation_must_be_object(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, ["add"])  # type: ignore[list-item]

    def test_unknown_op_rejected(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "frob", "path": ""}])

    def test_path_must_be_string(self):
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "remove", "path": 3}])

    def test_all_errors_are_json_patch_errors(self):
        for patch in (
            [{"op": "remove", "path": "/x"}],
            [{"op": "test", "path": "/x", "value": 1}],
            [{"op": "bogus", "path": ""}],
        ):
            with self.assertRaises(JsonPatchError):
                apply_patch({}, patch)


if __name__ == "__main__":
    unittest.main()
