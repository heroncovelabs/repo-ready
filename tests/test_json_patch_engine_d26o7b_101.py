import copy
import unittest

from repo_ready.json_patch_engine_d26o7b_101 import (
    PatchError,
    PointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde01_is_tilde1(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape_rejected(self):
        for bad in ("~", "~2", "a~"):
            with self.subTest(token=bad), self.assertRaises(PointerError):
                unescape_token(bad)

    def test_escape_roundtrip(self):
        for tok in ("a/b", "m~n", "~1", "x"):
            self.assertEqual(unescape_token(escape_token(tok)), tok)

    def test_parse_pointer_forms(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(PointerError):
            parse_pointer("a/b")

    def test_resolve_dict_and_list(self):
        doc = {"a": [10, {"b": "x/y"}], "c~d": 5}
        self.assertEqual(resolve_pointer(doc, "/a/1/b"), "x/y")
        self.assertEqual(resolve_pointer(doc, "/a/0"), 10)
        self.assertEqual(resolve_pointer(doc, "/c~0d"), 5)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_missing_key_raises(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/b")

    def test_resolve_through_scalar_raises(self):
        with self.assertRaises(PointerError):
            resolve_pointer({"a": 1}, "/a/b")

    def test_apply_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}], "c": "x"}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": [1]}},
            {"op": "replace", "path": "/a/1/b", "value": 9},
            {"op": "remove", "path": "/c"},
        ]
        patch_copy = copy.deepcopy(patch)
        doc_copy = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, doc_copy)
        self.assertEqual(patch, patch_copy)
        self.assertEqual(result, {"a": [1, {"b": 9}, {"new": [1]}]})

    def test_add_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestOperations(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]),
            {"a": 2},
        )

    def test_add_array_insert_middle(self):
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_append_with_dash(self):
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1]
        )

    def test_remove_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element(self):
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3]
        )

    def test_remove_missing_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_root_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
            {"a": 5},
        )

    def test_replace_array_element(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]),
            [9, 2],
        )

    def test_replace_missing_key_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_replace_root(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "s"}]),
            "s",
        )

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch(
                {"a": {"x": 1}, "b": {}},
                [{"op": "move", "from": "/a/x", "path": "/b/y"}],
            ),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_array_element(self):
        self.assertEqual(
            apply_patch(
                [1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]
            ),
            [2, 3, 1],
        )

    def test_move_onto_same_path_is_noop(self):
        doc = {"a": [1]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc
        )

    def test_copy_object_member(self):
        self.assertEqual(
            apply_patch(
                {"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]
            ),
            {"a": {"x": [1]}, "b": {"x": [1]}},
        )

    def test_copy_is_deep(self):
        result = apply_patch(
            {"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}]
        )
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_success_is_noop(self):
        doc = {"a": [1, "x", None]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, "x", None]}]),
            doc,
        )

    def test_test_failure_raises(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_nested_mismatch_raises(self):
        with self.assertRaises(PatchError):
            apply_patch(
                {"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2, 3]}]
            )


class TestAtomicRollback(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/a"},
            {"op": "test", "path": "/a", "value": 1},  # fails: /a was removed
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_op_midway_leaves_input_unchanged(self):
        doc = {"list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/list/0", "value": 9},
            {"op": "move", "from": "/list/0", "path": "/list/1/bad"},
        ]
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_test_then_success_not_partially_applied(self):
        doc = {"a": 1}
        with self.assertRaises(PatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "test", "path": "/a", "value": 999},
                ],
            )
        self.assertEqual(doc, {"a": 1})


class TestArrayIndexValidation(unittest.TestCase):
    def assertRejected(self, doc, op):
        with self.assertRaises(PatchError):
            apply_patch(doc, [op])

    def test_non_numeric_index_rejected(self):
        self.assertRejected([1], {"op": "replace", "path": "/x", "value": 0})

    def test_leading_zero_index_rejected(self):
        self.assertRejected([1, 2], {"op": "replace", "path": "/01", "value": 0})

    def test_negative_index_rejected(self):
        self.assertRejected([1, 2], {"op": "remove", "path": "/-1"})

    def test_out_of_range_index_rejected(self):
        self.assertRejected([1, 2], {"op": "remove", "path": "/2"})
        self.assertRejected([1, 2], {"op": "replace", "path": "/5", "value": 0})

    def test_add_index_past_end_rejected(self):
        self.assertRejected([1, 2], {"op": "add", "path": "/3", "value": 0})

    def test_add_index_equal_to_length_allowed(self):
        self.assertEqual(
            apply_patch([1, 2], [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3]
        )

    def test_dash_rejected_for_remove_replace_test_copy_source(self):
        self.assertRejected([1], {"op": "remove", "path": "/-"})
        self.assertRejected([1], {"op": "replace", "path": "/-", "value": 0})
        self.assertRejected([1], {"op": "test", "path": "/-", "value": 1})
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "copy", "from": "/-", "path": "/0"}])

    def test_index_into_object_key_numeric_string_allowed(self):
        self.assertEqual(
            apply_patch({"0": "a"}, [{"op": "replace", "path": "/0", "value": "b"}]),
            {"0": "b"},
        )


class TestMissingParentsAndMoves(unittest.TestCase):
    def test_add_missing_parent_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_through_scalar_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_replace_missing_parent_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "replace", "path": "/a/b", "value": 1}])

    def test_move_missing_source_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_into_own_descendant_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch(
                {"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}]
            )

    def test_move_into_own_descendant_array_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch([[1]], [{"op": "move", "from": "/0", "path": "/0/0"}])

    def test_move_prefix_lookalike_not_descendant(self):
        # "/ab" is not a descendant of "/a".
        self.assertEqual(
            apply_patch(
                {"a": 1, "x": {}},
                [{"op": "move", "from": "/a", "path": "/x/ab"}],
            ),
            {"x": {"ab": 1}},
        )

    def test_copy_into_own_descendant_allowed(self):
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "copy", "from": "", "path": "/a"}]),
            {"a": {"a": 1}},
        )


class TestPatchFormatErrors(unittest.TestCase):
    def assertPatchError(self, doc, patch):
        with self.assertRaises(PatchError):
            apply_patch(doc, patch)

    def test_patch_not_list(self):
        self.assertPatchError({}, {"op": "add"})

    def test_operation_not_object(self):
        self.assertPatchError({}, ["add"])

    def test_unknown_op(self):
        self.assertPatchError({}, [{"op": "frobnicate", "path": ""}])

    def test_missing_path(self):
        self.assertPatchError({}, [{"op": "add", "value": 1}])

    def test_missing_value_for_add_replace_test(self):
        self.assertPatchError({"a": 1}, [{"op": "add", "path": "/b"}])
        self.assertPatchError({"a": 1}, [{"op": "replace", "path": "/a"}])
        self.assertPatchError({"a": 1}, [{"op": "test", "path": "/a"}])

    def test_missing_from_for_move_copy(self):
        self.assertPatchError({"a": 1}, [{"op": "move", "path": "/b"}])
        self.assertPatchError({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_bad_pointer_syntax_wrapped_as_patch_error(self):
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "a"}])
        self.assertPatchError({"a": 1}, [{"op": "remove", "path": "/a~2"}])


if __name__ == "__main__":
    unittest.main()
