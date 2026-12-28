import copy
import dataclasses
import unittest

from repo_ready.d28f_json_patch_003 import (
    MAX_DEPTH,
    OPERATIONS,
    UNSET,
    JsonPatchError,
    JsonPatchTestError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_operation,
    parse_pointer,
)


def op(name, path, value=UNSET):
    if value is UNSET:
        return {"op": name, "path": path}
    return {"op": name, "path": path, "value": value}


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_split_on_slash(self):
        self.assertEqual(parse_pointer("/a/b/0"), ("a", "b", "0"))

    def test_empty_token_is_valid_key(self):
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_tilde_escapes_decode_in_rfc_order(self):
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_pointer_without_leading_slash_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_is_rejected(self):
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_str_pointer_is_type_error(self):
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(TypeError):
                parse_pointer(bad)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self):
        self.assertTrue(json_equal(1, 1.0))

    def test_none_only_equals_none(self):
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, ""))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal([], {}))

    def test_non_json_value_is_type_error(self):
        with self.assertRaises(TypeError):
            json_equal({1, 2}, {1, 2})


class TestParseOperation(unittest.TestCase):
    def test_add_record(self):
        self.assertEqual(
            parse_operation({"op": "add", "path": "/a", "value": 1}),
            PatchOperation(op="add", path="/a", value=1),
        )

    def test_remove_has_no_value(self):
        self.assertIs(parse_operation({"op": "remove", "path": "/a"}).value, UNSET)

    def test_non_mapping_is_type_error(self):
        for bad in (["op"], "op", None, 3):
            with self.subTest(record=bad), self.assertRaises(TypeError):
                parse_operation(bad)

    def test_missing_keys_are_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_operation({"path": "/a", "value": 1})
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "add", "value": 1})

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "add", "path": "/a", "value": 1, "from": "/b"})

    def test_non_str_key_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "add", "path": "/a", "value": 1, 5: "x"})

    def test_unsupported_op_is_rejected(self):
        for name in ("move", "copy", "ADD", "", "add "):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                parse_operation({"op": name, "path": "/a"})

    def test_op_of_wrong_type_is_type_error_before_compare(self):
        for bad in (["add"], {"add": 1}, None, 1):
            with self.subTest(op=bad), self.assertRaises(TypeError):
                parse_operation({"op": bad, "path": "/a", "value": 1})

    def test_path_of_wrong_type_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_operation({"op": "add", "path": ["/a"], "value": 1})

    def test_invalid_pointer_in_record_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "add", "path": "a", "value": 1})

    def test_value_required_for_add_replace_test(self):
        for name in ("add", "replace", "test"):
            with self.subTest(op=name), self.assertRaises(JsonPatchError):
                parse_operation({"op": name, "path": "/a"})

    def test_remove_with_value_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_operation({"op": "remove", "path": "/a", "value": 1})

    def test_explicit_none_value_is_a_value(self):
        self.assertIsNone(parse_operation({"op": "replace", "path": "/a", "value": None}).value)

    def test_operation_is_frozen(self):
        record = parse_operation({"op": "add", "path": "/a", "value": 1})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.path = "/b"

    def test_operation_copies_value(self):
        payload = {"k": [1]}
        record = PatchOperation(op="add", path="/a", value=payload)
        payload["k"].append(2)
        self.assertEqual(record.value, {"k": [1]})

    def test_operations_constant(self):
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))


class TestValueValidation(unittest.TestCase):
    def test_nan_value_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=float("nan"))

    def test_infinite_value_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=float("inf"))

    def test_huge_int_value_is_accepted_without_overflow(self):
        big = 10**400
        result = apply_patch({}, [op("add", "/a", big)])
        self.assertEqual(result, {"a": big})

    def test_non_json_value_is_type_error(self):
        for bad in ({1, 2}, object(), (1, 2), b"x"):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                PatchOperation(op="add", path="/a", value=bad)

    def test_non_str_dict_key_is_type_error(self):
        with self.assertRaises(TypeError):
            PatchOperation(op="add", path="/a", value={1: "x"})

    def test_cycle_is_rejected(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=cyclic)

    def test_too_deep_value_is_rejected(self):
        deep = None
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=deep)

    def test_document_must_be_json(self):
        with self.assertRaises(TypeError):
            apply_patch({"a": {1, 2}}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("nan")}, [])


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/b", 2)]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/a", 9)]), {"a": 9})

    def test_add_array_insert_at_index(self):
        self.assertEqual(apply_patch([1, 3], [op("add", "/1", 2)]), [1, 2, 3])

    def test_add_array_at_length_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/1", 2)]), [1, 2])

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/-", 2)]), [1, 2])

    def test_add_to_empty_array_at_zero(self):
        self.assertEqual(apply_patch([], [op("add", "/0", "x")]), ["x"])

    def test_add_at_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "", [1])]), [1])

    def test_add_null_value(self):
        self.assertEqual(apply_patch({}, [op("add", "/a", None)]), {"a": None})

    def test_add_array_index_past_end_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("add", "/2", 9)])

    def test_add_with_missing_parent_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("add", "/a/b", 1)])

    def test_add_into_scalar_parent_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("add", "/a/b", 1)])


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a")]), {"b": 2})

    def test_remove_array_element_shifts_rest(self):
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/1")]), [1, 3])

    def test_remove_last_array_element(self):
        self.assertEqual(apply_patch([1, 2], [op("remove", "/1")]), [1])

    def test_remove_missing_member_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("remove", "/b")])

    def test_remove_array_index_at_length_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("remove", "/1")])

    def test_remove_dash_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("remove", "/-")])

    def test_remove_root_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("remove", "")])


class TestApplyReplace(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", 2)]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [op("replace", "/0", 9)]), [9, 2])

    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", "x")]), "x")

    def test_replace_missing_member_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("replace", "/a", 1)])

    def test_replace_array_index_at_length_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("replace", "/1", 2)])

    def test_replace_dash_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("replace", "/-", 2)])


class TestApplyTest(unittest.TestCase):
    def test_matching_test_passes_and_leaves_document(self):
        self.assertEqual(apply_patch({"a": [1, 2]}, [op("test", "/a", [1, 2])]), {"a": [1, 2]})

    def test_mismatch_raises_test_error(self):
        with self.assertRaises(JsonPatchTestError) as ctx:
            apply_patch({"a": 1}, [op("test", "/a", 2)])
        self.assertEqual(ctx.exception.index, 0)

    def test_test_is_strict_about_bool_and_number(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [op("test", "/a", True)])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": False}, [op("test", "/a", 0)])

    def test_test_is_strict_about_null_and_empty(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": None}, [op("test", "/a", "")])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": []}, [op("test", "/a", {})])

    def test_test_missing_target_is_plain_error(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [op("test", "/a", 1)])
        self.assertNotIsInstance(ctx.exception, JsonPatchTestError)

    def test_test_on_root(self):
        apply_patch({"a": 1}, [op("test", "", {"a": 1})])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 1}, [op("test", "", {"a": 2})])


class TestPointerTraversal(unittest.TestCase):
    def test_nested_escaped_keys(self):
        doc = {"a/b": {"m~n": [10, 20]}}
        self.assertEqual(
            apply_patch(doc, [op("replace", "/a~1b/m~0n/1", 99)]),
            {"a/b": {"m~n": [10, 99]}},
        )

    def test_leading_zero_index_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [op("replace", "/01", 0)])

    def test_signed_or_non_digit_index_is_rejected(self):
        for bad in ("-1", "+1", "1x", " 1", "1.0", "\u0661"):
            with self.subTest(index=bad), self.assertRaises(JsonPatchError):
                apply_patch([1, 2], [op("replace", "/" + bad, 0)])

    def test_zero_index_is_valid(self):
        self.assertEqual(apply_patch([1, 2], [op("replace", "/0", 0)]), [0, 2])

    def test_traversal_into_scalar_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("test", "/a/b", 1)])

    def test_traversal_missing_member_is_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {}}, [op("test", "/a/b/c", 1)])


class TestAtomicity(unittest.TestCase):
    def test_failure_in_middle_leaves_input_untouched(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        ops = [
            op("add", "/a/-", 3),
            op("replace", "/b/c", 4),
            op("remove", "/missing"),
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, ops)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failing_test_rolls_back_earlier_ops(self):
        doc = {"v": 1}
        with self.assertRaises(JsonPatchTestError):
            apply_patch(doc, [op("replace", "/v", 2), op("test", "/v", 1)])
        self.assertEqual(doc, {"v": 1})

    def test_result_does_not_alias_input(self):
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [])
        result["a"]["b"].append(2)
        self.assertEqual(doc, {"a": {"b": [1]}})

    def test_inserted_value_is_copied(self):
        payload = {"k": [1]}
        result = apply_patch({}, [op("add", "/a", payload)])
        payload["k"].append(2)
        self.assertEqual(result, {"a": {"k": [1]}})

    def test_empty_patch_returns_copy(self):
        doc = {"a": 1}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_each_operation_applies_to_previous_result(self):
        result = apply_patch(
            {"list": []},
            [op("add", "/list/-", 1), op("add", "/list/-", 2), op("replace", "/list/0", 5)],
        )
        self.assertEqual(result, {"list": [5, 2]})


class TestApplyInputValidation(unittest.TestCase):
    def test_operations_must_be_list_or_tuple(self):
        for bad in (None, {"op": "test"}, "abc", op("test", "", 1), 3):
            with self.subTest(operations=bad), self.assertRaises(TypeError):
                apply_patch({}, bad)

    def test_tuple_of_operations_accepted(self):
        self.assertEqual(apply_patch({}, (op("add", "/a", 1),)), {"a": 1})

    def test_operation_item_of_wrong_type(self):
        for bad in (["add", "/a"], "add", None, 1):
            with self.subTest(item=bad), self.assertRaises(TypeError):
                apply_patch({}, [bad])

    def test_patch_operation_instance_accepted(self):
        record = PatchOperation(op="add", path="/a", value=1)
        self.assertEqual(apply_patch({}, [record]), {"a": 1})

    def test_invalid_record_inside_list_is_rejected_before_applying(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op("replace", "/a", 2), {"op": "move", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})

    def test_error_message_names_operation(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [op("remove", "/x")])
        self.assertIn("operation 0", str(ctx.exception))
        self.assertIn("/x", str(ctx.exception))

    def test_errors_are_value_errors(self):
        with self.assertRaises(ValueError):
            apply_patch({}, [op("remove", "/x")])


class TestDeterminism(unittest.TestCase):
    def test_same_input_gives_same_output(self):
        doc = {"z": [1, 2], "a": {"k": None}}
        ops = [op("add", "/a/n", 1), op("remove", "/z/0"), op("test", "/z/0", 2)]
        first = apply_patch(doc, ops)
        second = apply_patch(doc, ops)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a"])
        self.assertEqual(list(first["a"]), ["k", "n"])


if __name__ == "__main__":
    unittest.main()
