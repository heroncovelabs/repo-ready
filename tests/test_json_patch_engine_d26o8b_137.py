import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_137 import (
    JsonPatchError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_one_and_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        # ~01 must decode to "~1", not "/" (order of decoding matters).
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_valid(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//"), ["", ""])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class ResolvePointerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a/b": {"m~n": [10, {"x": True}]}, "list": [1, 2]}

    def test_traverses_dicts_and_lists(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/m~0n/0"), 10)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b/m~0n/1/x"), True)
        self.assertIs(resolve_pointer(self.doc, ""), self.doc)

    def test_missing_member_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.doc, "/nope")

    def test_index_out_of_range_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.doc, "/list/2")

    def test_invalid_array_index_errors(self) -> None:
        for bad in ("/list/-", "/list/01", "/list/+1", "/list/x", "/list/ 1"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(self.doc, bad)

    def test_traverse_scalar_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer(self.doc, "/list/0/deeper")


class JsonEqualTests(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self) -> None:
        self.assertTrue(json_equal(1, 1.0))

    def test_nested_structures(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal([1], {"0": 1}))


class AddTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_add_list_inserts_at_index(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]}
        )

    def test_add_list_end_with_dash(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_list_index_equal_to_length(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]),
            {"l": [1, 2]},
        )

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_list_index_past_end_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])

    def test_add_missing_parent_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_to_scalar_parent_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_invalid_list_index_errors(self) -> None:
        for bad in ("-1", "01", "x"):
            with self.subTest(index=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"l": []}, [{"op": "add", "path": f"/l/{bad}", "value": 0}])


class RemoveTests(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_list_out_of_range_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_root_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"}
        )

    def test_replace_list_element(self) -> None:
        self.assertEqual(
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 5}]),
            {"l": [5, 2]},
        )

    def test_replace_missing_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)


class MoveTests(unittest.TestCase):
    def test_move_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1}
        )

    def test_move_between_lists(self) -> None:
        doc = {"x": [1, 2], "y": []}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/x/0", "path": "/y/-"}]),
            {"x": [2], "y": [1]},
        )

    def test_move_onto_self_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_errors(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])

    def test_move_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])

    def test_move_list_into_own_descendant_errors(self) -> None:
        doc = {"l": [{"x": 1}]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/l/0", "path": "/l/0/y"}])

    def test_move_prefix_string_sibling_is_allowed(self) -> None:
        # "/ab" is not a descendant of "/a" even though the strings share a prefix.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1}
        )


class CopyTests(unittest.TestCase):
    def test_copy_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]),
            {"a": [1], "b": [1]},
        )

    def test_copy_is_deep(self) -> None:
        result = apply_patch(
            {"a": {"n": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/n/-", "value": 2}]
        )
        self.assertEqual(result, {"a": {"n": [1]}, "b": {"n": [1, 2]}})

    def test_copy_missing_source_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])

    def test_copy_missing_parent_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


class TestOpTests(unittest.TestCase):
    def test_test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "c"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), doc)

    def test_test_fails_on_unequal_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_distinguishes_bool_from_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_missing_path_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class AtomicityTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_later_op_leaves_input_unchanged(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a/b", "value": 2},
            {"op": "move", "from": "/a", "path": "/a/c"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        original = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3}])
        self.assertEqual(result, {"a": [1, {"b": 3}]})
        self.assertEqual(doc, original)

    def test_patch_value_is_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EscapingTests(unittest.TestCase):
    def test_add_with_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]), {"a/b": 1}
        )

    def test_escaped_key_addresses_literal_name(self) -> None:
        doc = {"a/b": 1, "a": {"b": 2}}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 3}]),
            {"a/b": 3, "a": {"b": 2}},
        )

    def test_tilde_keys(self) -> None:
        self.assertEqual(
            apply_patch({"m~n": 1}, [{"op": "remove", "path": "/m~0n"}]), {}
        )


class OperationValidationTests(unittest.TestCase):
    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_operation_must_be_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])

    def test_unknown_op_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_path_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove"}])

    def test_missing_value_errors(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_missing_from_errors(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/b"}])

    def test_invalid_pointer_in_operation_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


if __name__ == "__main__":
    unittest.main()
