import unittest

from repo_ready.d30a_json_patch_013 import (
    NO_VALUE,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_are_unescaped(self):
        self.assertEqual(parse_pointer("/a~1b/c~0d/"), ("a/b", "c~d", ""))

    def test_missing_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_bad_escape_rejected(self):
        for bad in ("/a~", "/a~2", "/~x"):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_non_string_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class JsonEqualTests(unittest.TestCase):
    def test_bool_is_not_number(self):
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self):
        self.assertTrue(json_equal(1, 1.0))

    def test_nested_structures(self):
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": [1]}, {"a": [1, 2]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("1", 1))


class PatchOperationTests(unittest.TestCase):
    def test_valid_operations(self):
        PatchOperation("add", "/a", 1)
        PatchOperation("replace", "", None)
        PatchOperation("test", "/a", [])
        PatchOperation("remove", "/a")

    def test_unsupported_op_rejected(self):
        for op in ("move", "copy", "ADD", "", None):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op, "/a", 1)  # type: ignore[arg-type]

    def test_value_required_for_value_ops(self):
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op, "/a")

    def test_value_forbidden_for_remove(self):
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_non_json_value_rejected(self):
        for bad in (float("nan"), float("inf"), (1, 2), {1: "x"}, object()):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    PatchOperation("add", "/a", bad)

    def test_is_frozen(self):
        op = PatchOperation("remove", "/a")
        with self.assertRaises(Exception):
            op.path = "/b"  # type: ignore[misc]


class ParsePatchTests(unittest.TestCase):
    def test_empty_patch(self):
        self.assertEqual(parse_patch([]), ())

    def test_mappings_are_converted_in_order(self):
        ops = parse_patch(
            [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/a"}]
        )
        self.assertEqual(ops[0], PatchOperation("add", "/a", 1))
        self.assertIs(ops[1].value, NO_VALUE)

    def test_patch_must_be_list(self):
        for bad in ("add", b"x", {"op": "remove"}, None, 3):
            with self.subTest(patch=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch(bad)  # type: ignore[arg-type]

    def test_tuple_patch_accepted(self):
        self.assertEqual(parse_patch((PatchOperation("remove", "/a"),))[0].op, "remove")

    def test_non_mapping_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_patch(["add /a"])

    def test_missing_members_rejected(self):
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(item=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch([bad])

    def test_unknown_members_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_error_names_operation_position(self):
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove"}])
        self.assertIn("operation 1", str(ctx.exception))


class ApplyPatchHappyPathTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_index_and_append(self):
        doc = {"xs": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/0", "value": 0}])["xs"], [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/2", "value": 3}])["xs"], [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/xs/-", "value": 3}])["xs"], [1, 2, 3])

    def test_remove_object_and_array_members(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "/0", "value": None}]), [None])

    def test_test_passes_and_document_unchanged(self):
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2.0]}])
        self.assertEqual(result, doc)

    def test_root_replace_and_test(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": 5}]), 5)
        self.assertEqual(apply_patch(7, [{"op": "test", "path": "", "value": 7}]), 7)

    def test_empty_patch_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_operations_apply_in_order(self):
        result = apply_patch(
            {"xs": []},
            [
                {"op": "add", "path": "/xs/-", "value": 1},
                {"op": "add", "path": "/xs/-", "value": 2},
                {"op": "remove", "path": "/xs/0"},
            ],
        )
        self.assertEqual(result, {"xs": [2]})

    def test_escaped_keys(self):
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_patch_values_are_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_accepts_patch_operation_instances(self):
        result = apply_patch({"a": 1}, [PatchOperation("remove", "/a")])
        self.assertEqual(result, {})

    def test_input_document_never_mutated(self):
        doc = {"xs": [1, 2], "m": {"a": 1}}
        apply_patch(doc, [{"op": "remove", "path": "/xs/0"}, {"op": "add", "path": "/m/b", "value": 2}])
        self.assertEqual(doc, {"xs": [1, 2], "m": {"a": 1}})


class ApplyPatchFailureTests(unittest.TestCase):
    def assertFails(self, doc, patch):
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_rollback_on_later_failure(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertIn("operation 1", str(ctx.exception))
        self.assertEqual(doc, {"a": 1})

    def test_rollback_on_failed_test(self):
        doc = {"xs": [1]}
        self.assertFails(
            doc,
            [
                {"op": "add", "path": "/xs/-", "value": 2},
                {"op": "test", "path": "/xs", "value": [1]},
            ],
        )
        self.assertEqual(doc, {"xs": [1]})

    def test_test_mismatch(self):
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])
        self.assertFails({"a": {}}, [{"op": "test", "path": "/a", "value": []}])

    def test_add_requires_existing_parent(self):
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_array_out_of_bounds(self):
        self.assertFails([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_array_index_must_be_canonical(self):
        for bad in ("01", "-1", "+1", "1.0", "x", " 1", ""):
            with self.subTest(index=bad):
                self.assertFails([1, 2], [{"op": "add", "path": "/" + bad, "value": 0}])

    def test_remove_and_replace_missing_array_index(self):
        self.assertFails([1], [{"op": "remove", "path": "/1"}])
        self.assertFails([1], [{"op": "replace", "path": "/1", "value": 0}])
        self.assertFails([], [{"op": "remove", "path": "/-"}])
        self.assertFails([], [{"op": "replace", "path": "/-", "value": 0}])

    def test_remove_and_replace_missing_object_member(self):
        self.assertFails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 0}])

    def test_cannot_remove_root(self):
        self.assertFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_cannot_descend_into_scalar(self):
        self.assertFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_missing_target_for_test(self):
        self.assertFails({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_invalid_document_rejected(self):
        self.assertFails({"a": float("nan")}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({1: "x"}, [])  # type: ignore[dict-item]
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1,)}, [])

    def test_malformed_patch_rejected_before_applying(self):
        doc = {"a": 1}
        self.assertFails(doc, [{"op": "move", "path": "/a", "from": "/b"}])
        self.assertFails(doc, "remove")  # type: ignore[arg-type]
        self.assertEqual(doc, {"a": 1})

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
