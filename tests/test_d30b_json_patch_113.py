import copy
import unittest

from repo_ready.d30b_json_patch_113 import (
    MAX_DEPTH,
    MISSING,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    operations_from_json,
    parse_pointer,
    validate_json_value,
)


def add(path, value):
    return PatchOperation("add", path, value)


def replace(path, value):
    return PatchOperation("replace", path, value)


def remove(path):
    return PatchOperation("remove", path)


def op_test(path, value):
    return PatchOperation("test", path, value)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_simple_and_nested_tokens(self):
        self.assertEqual(parse_pointer("/a/b/0"), ("a", "b", "0"))

    def test_escapes_are_unescaped_in_order(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d/~01"), ("a/b", "c~d", "~1"))

    def test_empty_token_is_allowed(self):
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_tilde_escape(self):
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_rejects_non_string_pointer(self):
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=bad):
                with self.assertRaises(TypeError):
                    parse_pointer(bad)


class TestPatchOperationValidation(unittest.TestCase):
    def test_valid_operations_construct(self):
        self.assertEqual(add("/a", 1).op, "add")
        self.assertIs(remove("/a").value, MISSING)

    def test_unknown_op_rejected(self):
        for op in ("move", "copy", "ADD", "", "add "):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op, "/a", 1)

    def test_non_string_op_is_type_error(self):
        for op in (None, 1, ["add"]):
            with self.subTest(op=op):
                with self.assertRaises(TypeError):
                    PatchOperation(op, "/a", 1)

    def test_non_string_path_is_type_error(self):
        for path in (None, 0, ["/a"]):
            with self.subTest(path=path):
                with self.assertRaises(TypeError):
                    PatchOperation("add", path, 1)

    def test_malformed_path_rejected_at_construction(self):
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "a", 1)

    def test_add_replace_test_require_value(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op, "/a")

    def test_remove_rejects_value(self):
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_none_is_a_legal_value(self):
        self.assertIsNone(add("/a", None).value)

    def test_value_is_validated(self):
        with self.assertRaises(JsonPatchError):
            add("/a", float("nan"))
        with self.assertRaises(JsonPatchError):
            add("/a", {1: "x"})
        with self.assertRaises(JsonPatchError):
            add("/a", (1, 2))
        with self.assertRaises(JsonPatchError):
            add("/a", {1, 2})

    def test_operation_is_frozen(self):
        op = add("/a", 1)
        with self.assertRaises(Exception):
            op.path = "/b"  # type: ignore[misc]


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_json_types(self):
        validate_json_value({"a": [1, 2.5, "x", True, None, {"b": []}]})

    def test_rejects_infinite_float(self):
        for bad in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(bad)

    def test_accepts_huge_int_without_overflow(self):
        validate_json_value(10**400)

    def test_rejects_non_string_keys(self):
        with self.assertRaises(JsonPatchError):
            validate_json_value({None: 1})

    def test_rejects_unsupported_types(self):
        for bad in (object(), b"x", 1j):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(bad)

    def test_rejects_nesting_beyond_max_depth(self):
        value = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(JsonPatchError):
            validate_json_value(value)

    def test_accepts_nesting_at_max_depth(self):
        value = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        validate_json_value(value)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_number_equality_by_value(self):
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 2))

    def test_none_only_equals_none(self):
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("", None))

    def test_string_not_equal_to_number(self):
        self.assertFalse(json_equal("1", 1))

    def test_list_order_and_length_matter(self):
        self.assertTrue(json_equal([1, 2], [1, 2]))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal([1], [1, 2]))

    def test_dict_keys_must_match(self):
        self.assertTrue(json_equal({"a": 1}, {"a": 1.0}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))

    def test_container_vs_scalar_is_unequal(self):
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal([], None))


class TestApplyPatchRfcExamples(unittest.TestCase):
    """Examples from RFC 6902 appendix A (subset of operations)."""

    def test_add_object_member(self):
        doc = {"foo": "bar"}
        result = apply_patch(doc, [add("/baz", "qux")])
        self.assertEqual(result, {"foo": "bar", "baz": "qux"})

    def test_add_array_element_at_index(self):
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(doc, [add("/foo/1", "qux")])
        self.assertEqual(result, {"foo": ["bar", "qux", "baz"]})

    def test_add_array_append_with_dash(self):
        result = apply_patch({"foo": [1]}, [add("/foo/-", 2)])
        self.assertEqual(result, {"foo": [1, 2]})

    def test_add_replaces_existing_object_member(self):
        result = apply_patch({"a": 1}, [add("/a", 2)])
        self.assertEqual(result, {"a": 2})

    def test_remove_object_member(self):
        result = apply_patch({"foo": "bar", "baz": 1}, [remove("/baz")])
        self.assertEqual(result, {"foo": "bar"})

    def test_remove_array_element(self):
        result = apply_patch({"foo": ["a", "b", "c"]}, [remove("/foo/1")])
        self.assertEqual(result, {"foo": ["a", "c"]})

    def test_replace_member(self):
        result = apply_patch({"baz": "qux"}, [replace("/baz", "boo")])
        self.assertEqual(result, {"baz": "boo"})

    def test_replace_array_element(self):
        result = apply_patch({"foo": [1, 2]}, [replace("/foo/0", 9)])
        self.assertEqual(result, {"foo": [9, 2]})

    def test_test_success_passes_document_through(self):
        doc = {"baz": "qux", "foo": ["a", 2]}
        self.assertEqual(
            apply_patch(doc, [op_test("/baz", "qux"), op_test("/foo/1", 2)]), doc
        )

    def test_test_failure_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"baz": "qux"}, [op_test("/baz", "bar")])

    def test_test_distinguishes_bool_from_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op_test("/a", True)])

    def test_test_missing_path_raises(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op_test("/b", 1)])

    def test_test_numeric_equality_across_int_float(self):
        apply_patch({"a": 1}, [op_test("/a", 1.0)])


class TestApplyPatchRoot(unittest.TestCase):
    def test_replace_root(self):
        self.assertEqual(apply_patch({"a": 1}, [replace("", [1])]), [1])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [add("", "x")]), "x")

    def test_test_root(self):
        self.assertEqual(apply_patch({"a": 1}, [op_test("", {"a": 1})]), {"a": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op_test("", {"a": 2})])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [remove("")])

    def test_empty_operation_list_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])


class TestApplyPatchArrayIndexes(unittest.TestCase):
    def test_add_at_length_is_append(self):
        self.assertEqual(apply_patch([1], [add("/1", 2)]), [1, 2])

    def test_add_beyond_length_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [add("/2", 2)])

    def test_add_dash_on_empty_array(self):
        self.assertEqual(apply_patch([], [add("/-", 1)]), [1])

    def test_dash_rejected_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [remove("/-")])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [replace("/-", 2)])

    def test_dash_rejected_for_test(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op_test("/-", 1)])

    def test_index_out_of_range_for_remove_replace_test(self):
        for op in (remove("/1"), replace("/1", 0), op_test("/1", 0)):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1], [op])

    def test_index_must_be_canonical_decimal(self):
        for bad in ("+1", "-1", "01", "1.0", " 1", "1 ", "1\n", "0x1", "१", ""):
            with self.subTest(index=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [replace("/" + bad, 0)])

    def test_zero_index_valid(self):
        self.assertEqual(apply_patch([1, 2], [replace("/0", 5)]), [5, 2])

    def test_remove_from_empty_array_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([], [remove("/0")])

    def test_add_into_empty_array_at_zero_fails_only_if_not_dash(self):
        self.assertEqual(apply_patch([], [add("/0", 1)]), [1])
        with self.assertRaises(JsonPatchError):
            apply_patch([], [add("/1", 1)])


class TestApplyPatchErrors(unittest.TestCase):
    def test_missing_intermediate_container(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [add("/a/b", 1)])

    def test_descend_into_scalar_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [add("/a/b", 1)])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": "str"}, [op_test("/a/b", 1)])

    def test_replace_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [replace("/a", 1)])

    def test_remove_missing_member_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [remove("/a")])

    def test_remove_on_scalar_parent_fails(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [remove("/a/b")])

    def test_wrong_document_type_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1,)}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("inf")}, [])

    def test_operations_must_be_list_or_tuple(self):
        for bad in (None, {}, "abc", PatchOperation("remove", "/a")):
            with self.subTest(operations=bad):
                with self.assertRaises(TypeError):
                    apply_patch({"a": 1}, bad)

    def test_each_operation_must_be_patch_operation(self):
        for bad in ({"op": "add", "path": "/a", "value": 1}, ("add", "/a", 1), None):
            with self.subTest(item=bad):
                with self.assertRaises(TypeError):
                    apply_patch({}, [bad])

    def test_tuple_of_operations_accepted(self):
        self.assertEqual(apply_patch({}, (add("/a", 1),)), {"a": 1})


class TestAtomicRollback(unittest.TestCase):
    def test_failed_patch_leaves_input_unchanged(self):
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        ops = [add("/a/-", 9), replace("/b/c", 4), remove("/missing")]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ops)
        self.assertEqual(doc, snapshot)

    def test_failure_on_last_op_discards_earlier_changes(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [replace("/a", 2), op_test("/a", 1)])
        self.assertIn("operation 1", str(ctx.exception))
        self.assertEqual(doc, {"a": 1})

    def test_successful_patch_does_not_alias_input(self):
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [add("/a/b/-", 2)])
        self.assertEqual(doc, {"a": {"b": [1]}})
        self.assertEqual(result, {"a": {"b": [1, 2]}})

    def test_inserted_values_are_copied(self):
        value = {"x": [1]}
        op = add("/a", value)
        result = apply_patch({}, [op])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(op.value, {"x": [1]})
        self.assertEqual(apply_patch({}, [op]), {"a": {"x": [1]}})

    def test_value_mutated_to_non_json_is_rejected_at_apply(self):
        value = {"x": [1]}
        op = add("/a", value)
        value["x"].append(float("nan"))
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op])

    def test_operations_applied_in_order(self):
        result = apply_patch({}, [add("/a", 1), replace("/a", 2), add("/b", 3)])
        self.assertEqual(result, {"a": 2, "b": 3})


class TestOperationsFromJson(unittest.TestCase):
    def test_builds_operations_in_order(self):
        ops = operations_from_json(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "test", "path": "/a", "value": None},
            ]
        )
        self.assertEqual(
            [o.op for o in ops], ["add", "remove", "test"]
        )
        self.assertIs(ops[1].value, MISSING)
        self.assertIsNone(ops[2].value)

    def test_empty_list_gives_no_operations(self):
        self.assertEqual(operations_from_json([]), [])

    def test_top_level_must_be_list(self):
        for bad in (None, {}, (), "x", {"op": "add", "path": "/a"}):
            with self.subTest(records=bad):
                with self.assertRaises(TypeError):
                    operations_from_json(bad)

    def test_each_record_must_be_dict(self):
        for bad in (None, [], ("add", "/a"), "add", 1):
            with self.subTest(record=bad):
                with self.assertRaises(JsonPatchError):
                    operations_from_json([bad])

    def test_missing_op_or_path_rejected(self):
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(record=bad):
                with self.assertRaises(JsonPatchError):
                    operations_from_json([bad])

    def test_unknown_keys_rejected(self):
        with self.assertRaises(JsonPatchError):
            operations_from_json([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_error_names_failing_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            operations_from_json(
                [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}]
            )
        self.assertIn("operation 1", str(ctx.exception))

    def test_non_string_op_or_path_rejected(self):
        with self.assertRaises(TypeError):
            operations_from_json([{"op": 1, "path": "/a"}])
        with self.assertRaises(TypeError):
            operations_from_json([{"op": "remove", "path": None}])

    def test_unsupported_op_name_rejected(self):
        with self.assertRaises(JsonPatchError):
            operations_from_json([{"op": "move", "path": "/a"}])

    def test_remove_with_value_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            operations_from_json([{"op": "remove", "path": "/a", "value": 1}])

    def test_add_without_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            operations_from_json([{"op": "add", "path": "/a"}])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self):
        doc = {"z": [1, 2, {"k": "v"}], "a": 0}
        ops = [add("/z/-", 3), replace("/a", 1), remove("/z/0")]
        first = apply_patch(doc, ops)
        for _ in range(3):
            self.assertEqual(apply_patch(doc, ops), first)

    def test_object_key_order_follows_insertion(self):
        result = apply_patch({"b": 1}, [add("/a", 2), add("/c", 3)])
        self.assertEqual(list(result), ["b", "a", "c"])


if __name__ == "__main__":
    unittest.main()
