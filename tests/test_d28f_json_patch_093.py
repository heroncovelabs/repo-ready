import unittest
from collections import OrderedDict

from repo_ready.d28f_json_patch_093 import (
    MAX_DEPTH,
    OPERATIONS,
    UNSET,
    InvalidPatchError,
    JsonPatchError,
    PatchApplyError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


def op(name, path, value=UNSET):
    record = {"op": name, "path": path}
    if value is not UNSET:
        record["value"] = value
    return record


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self):
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_empty_token_is_empty_key(self):
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_escape_tilde_one_is_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))

    def test_escape_tilde_zero_is_tilde(self):
        self.assertEqual(parse_pointer("/a~0b"), ("a~b",))

    def test_escapes_decode_in_order(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_missing_leading_slash_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self):
        for bad in ("/a~", "/a~2", "/~x"):
            with self.subTest(path=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(bad)

    def test_non_string_pointer_rejected(self):
        for bad in (None, 0, b"/a", ["a"], ("a",)):
            with self.subTest(path=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(bad)


class TestPatchOperation(unittest.TestCase):
    def test_operations_constant(self):
        self.assertEqual(OPERATIONS, frozenset({"add", "remove", "replace", "test"}))

    def test_add_requires_value(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")

    def test_replace_and_test_require_value(self):
        for name in ("replace", "test"):
            with self.subTest(op=name):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation(name, "/a")

    def test_remove_rejects_value(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)

    def test_none_is_a_valid_value(self):
        self.assertIsNone(PatchOperation("add", "/a", None).value)

    def test_unsupported_op_rejected(self):
        for name in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=name):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation(name, "/a", 1)

    def test_invalid_path_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "a")

    def test_non_json_value_rejected(self):
        bad_values = [(1, 2), {1, 2}, float("nan"), float("inf"), b"x", object()]
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation("add", "/a", value)

    def test_non_string_object_key_rejected(self):
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", {1: "x"})

    def test_huge_int_is_accepted_without_overflow(self):
        big = 10 ** 400
        self.assertEqual(PatchOperation("add", "/a", big).value, big)

    def test_cyclic_value_rejected(self):
        cyc = []
        cyc.append(cyc)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", cyc)

    def test_too_deep_value_rejected(self):
        value = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", value)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_empty_tuple(self):
        self.assertEqual(parse_patch([]), ())

    def test_returns_operations_in_order(self):
        ops = parse_patch([op("add", "/a", 1), op("remove", "/b")])
        self.assertEqual(ops, (PatchOperation("add", "/a", 1), PatchOperation("remove", "/b")))

    def test_accepts_patch_operation_instances(self):
        given = PatchOperation("remove", "/a")
        self.assertEqual(parse_patch([given]), (given,))

    def test_patch_must_be_list_or_tuple(self):
        for bad in (None, {}, "ops", op("remove", "/a"), 3):
            with self.subTest(patch=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_patch(bad)

    def test_operation_must_be_mapping(self):
        for bad in (["add", "/a", 1], "remove", None, 7):
            with self.subTest(item=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([bad])

    def test_missing_members_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "value": 1}])

    def test_unknown_member_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_non_string_member_key_rejected(self):
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_error_names_operation_index(self):
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([op("remove", "/a"), op("bogus", "/a")])
        self.assertIn("operation 1", str(ctx.exception))

    def test_errors_are_value_errors(self):
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/b", 2)]), {"a": 1, "b": 2})

    def test_add_replaces_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/a", 5)]), {"a": 5})

    def test_add_array_element_at_index(self):
        self.assertEqual(apply_patch([1, 3], [op("add", "/1", 2)]), [1, 2, 3])

    def test_add_array_at_length_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/1", 2)]), [1, 2])

    def test_add_dash_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/-", 2)]), [1, 2])

    def test_add_to_empty_array_at_zero(self):
        self.assertEqual(apply_patch([], [op("add", "/0", "x")]), ["x"])

    def test_add_index_past_end_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("add", "/2", 2)])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "", [9])]), [9])

    def test_add_none_value(self):
        self.assertEqual(apply_patch({}, [op("add", "/a", None)]), {"a": None})

    def test_add_nested_into_missing_parent_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [op("add", "/a/b", 1)])

    def test_add_nested_into_existing_parent(self):
        self.assertEqual(apply_patch({"a": {}}, [op("add", "/a/b", 1)]), {"a": {"b": 1}})

    def test_add_leading_zero_index_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1, 2], [op("add", "/01", 0)])

    def test_add_non_numeric_array_token_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("add", "/x", 0)])

    def test_add_negative_index_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("add", "/-1", 0)])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a")]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/1")]), [1, 3])

    def test_remove_missing_key_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op("remove", "/b")])

    def test_remove_out_of_range_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("remove", "/1")])

    def test_remove_dash_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("remove", "/-")])

    def test_remove_root_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op("remove", "")])

    def test_remove_null_member_keeps_key_removed(self):
        self.assertEqual(apply_patch({"a": None}, [op("remove", "/a")]), {})


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", 2)]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [op("replace", "/0", 9)]), [9, 2])

    def test_replace_missing_key_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [op("replace", "/a", 1)])

    def test_replace_array_out_of_range_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("replace", "/1", 2)])

    def test_replace_dash_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("replace", "/-", 2)])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", "x")]), "x")


class TestTestOperation(unittest.TestCase):
    def test_passing_test_leaves_document(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [op("test", "/a", [1, 2])]), {"a": [1, 2]})

    def test_failing_test_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op("test", "/a", 2)])

    def test_test_missing_path_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [op("test", "/a", None)])

    def test_test_bool_is_not_int(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op("test", "/a", True)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": True}, [op("test", "/a", 1)])

    def test_test_zero_is_not_false(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 0}, [op("test", "/a", False)])

    def test_test_null_matches_only_null(self):
        apply_patch({"a": None}, [op("test", "/a", None)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 0}, [op("test", "/a", None)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": ""}, [op("test", "/a", None)])

    def test_test_string_is_not_number(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": "1"}, [op("test", "/a", 1)])

    def test_test_object_key_order_irrelevant(self):
        apply_patch({"a": {"x": 1, "y": 2}}, [op("test", "/a", {"y": 2, "x": 1})])

    def test_test_object_extra_key_fails(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": {"x": 1}}, [op("test", "/a", {"x": 1, "y": 2})])

    def test_test_array_length_must_match(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": [1]}, [op("test", "/a", [1, 1])])

    def test_test_root(self):
        apply_patch([1], [op("test", "", [1])])
        with self.assertRaises(PatchApplyError):
            apply_patch([1], [op("test", "", [2])])

    def test_test_int_and_float_compare_numerically(self):
        apply_patch({"a": 1}, [op("test", "/a", 1.0)])

    def test_test_huge_int_compares_without_overflow(self):
        big = 10 ** 400
        apply_patch({"a": big}, [op("test", "/a", big)])
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1.0}, [op("test", "/a", big)])


class TestPointerTraversal(unittest.TestCase):
    def test_escaped_keys_address_members(self):
        doc = {"a/b": 1, "c~d": 2}
        self.assertEqual(apply_patch(doc, [op("replace", "/a~1b", 5)]), {"a/b": 5, "c~d": 2})
        self.assertEqual(apply_patch(doc, [op("replace", "/c~0d", 6)]), {"a/b": 1, "c~d": 6})

    def test_descend_into_scalar_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [op("add", "/a/b", 2)])

    def test_descend_into_null_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": None}, [op("replace", "/a/b", 2)])

    def test_nested_array_index(self):
        doc = {"a": [{"b": 1}, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [op("replace", "/a/1/b", 9)]), {"a": [{"b": 1}, {"b": 9}]})

    def test_descend_into_out_of_range_index_rejected(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": []}, [op("replace", "/a/0/b", 1)])

    def test_dash_cannot_be_traversed(self):
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": [[1]]}, [op("replace", "/a/-/0", 1)])


class TestAtomicity(unittest.TestCase):
    def test_input_unchanged_on_success(self):
        doc = {"a": [1, {"b": 2}]}
        before = {"a": [1, {"b": 2}]}
        apply_patch(doc, [op("replace", "/a/1/b", 9), op("add", "/a/-", 3)])
        self.assertEqual(doc, before)

    def test_failure_rolls_back_all_operations(self):
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            op("replace", "/a", 2),
            op("add", "/list/-", 3),
            op("remove", "/missing"),
        ]
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": 1, "list": [1, 2]})

    def test_failed_test_rolls_back(self):
        doc = {"a": 1}
        with self.assertRaises(PatchApplyError):
            apply_patch(doc, [op("add", "/b", 2), op("test", "/a", 99)])
        self.assertEqual(doc, {"a": 1})

    def test_invalid_patch_detected_before_applying(self):
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [op("add", "/b", 2), {"op": "bogus", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})

    def test_result_does_not_alias_patch_value(self):
        value = {"x": [1]}
        result = apply_patch({}, [op("add", "/a", value)])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_result_does_not_alias_input_document(self):
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [])
        result["a"]["b"] = 2
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_empty_patch_returns_copy(self):
        doc = [1, {"a": 2}]
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestDocumentValidation(unittest.TestCase):
    def test_document_must_be_json(self):
        for bad in ({1, 2}, (1, 2), b"x", float("nan"), object(), {1: 2}):
            with self.subTest(document=bad):
                with self.assertRaises(InvalidPatchError):
                    apply_patch(bad, [])

    def test_document_cycle_rejected(self):
        cyc = {}
        cyc["self"] = cyc
        with self.assertRaises(InvalidPatchError):
            apply_patch(cyc, [])

    def test_document_too_deep_rejected(self):
        doc = []
        for _ in range(MAX_DEPTH + 5):
            doc = [doc]
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [])

    def test_shared_subtree_is_not_a_cycle(self):
        shared = [1]
        self.assertEqual(apply_patch({"a": shared, "b": shared}, []), {"a": [1], "b": [1]})

    def test_patch_must_be_list(self):
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})

    def test_ordered_dict_document_accepted_as_mapping(self):
        result = apply_patch(OrderedDict([("a", 1)]), [op("add", "/b", 2)])
        self.assertEqual(result, {"a": 1, "b": 2})
        self.assertEqual(list(result), ["a", "b"])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self):
        doc = {"z": 1, "a": [1, 2]}
        patch = [op("add", "/m", 3), op("remove", "/a/0"), op("replace", "/z", 0)]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a", "m"])

    def test_operations_apply_in_list_order(self):
        result = apply_patch([], [op("add", "/0", "a"), op("add", "/0", "b")])
        self.assertEqual(result, ["b", "a"])


if __name__ == "__main__":
    unittest.main()
