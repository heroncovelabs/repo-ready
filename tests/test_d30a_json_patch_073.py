import math
import unittest

from repo_ready.d30a_json_patch_073 import (
    MAX_DEPTH,
    JsonPatchError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_pointer,
)


def op(name, path, value=None):
    return {"op": name, "path": path, "value": value}


def rm(path):
    return {"op": "remove", "path": path}


class TestParsePointer(unittest.TestCase):
    def test_empty_is_whole_document(self):
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self):
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes_are_unescaped_in_order(self):
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_valid_key(self):
        self.assertEqual(parse_pointer("/"), ("",))

    def test_missing_leading_slash_rejected(self):
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self):
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_non_string_pointer_rejected(self):
        for bad in (None, 1, b"/a", ["a"]):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/b", 2)]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/a", 9)]), {"a": 9})

    def test_add_array_inserts_at_index(self):
        self.assertEqual(apply_patch([1, 3], [op("add", "/1", 2)]), [1, 2, 3])

    def test_add_array_dash_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/-", 2)]), [1, 2])

    def test_add_array_at_length_appends(self):
        self.assertEqual(apply_patch([1], [op("add", "/1", 2)]), [1, 2])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [op("add", "", [1])]), [1])

    def test_add_null_value_is_allowed(self):
        self.assertEqual(apply_patch({}, [op("add", "/x", None)]), {"x": None})

    def test_add_index_beyond_length_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("add", "/5", 2)])

    def test_add_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [op("add", "/01", 2)])

    def test_add_missing_parent_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("add", "/a/b", 1)])

    def test_add_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("add", "/a/b", 1)])

    def test_added_value_is_copied_not_aliased(self):
        value = {"k": [1]}
        result = apply_patch({}, [op("add", "/x", value)])
        value["k"].append(2)
        self.assertEqual(result, {"x": {"k": [1]}})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [rm("/a")]), {"b": 2})

    def test_remove_array_element(self):
        self.assertEqual(apply_patch([1, 2, 3], [rm("/1")]), [1, 3])

    def test_remove_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [rm("/b")])

    def test_remove_array_out_of_range_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [rm("/1")])

    def test_remove_dash_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [rm("/-")])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [rm("")])

    def test_remove_must_not_carry_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("remove", "/a", 1)])


class TestReplace(unittest.TestCase):
    def test_replace_object_member(self):
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", 2)]), {"a": 2})

    def test_replace_array_element(self):
        self.assertEqual(apply_patch([1, 2], [op("replace", "/0", 5)]), [5, 2])

    def test_replace_root(self):
        self.assertEqual(apply_patch([1], [op("replace", "", "x")]), "x")

    def test_replace_missing_member_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("replace", "/a", 1)])

    def test_replace_array_index_at_length_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("replace", "/1", 2)])

    def test_replace_dash_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [op("replace", "/-", 2)])


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self):
        self.assertEqual(apply_patch({"a": [1]}, [op("test", "/a", [1])]), {"a": [1]})

    def test_failing_test_raises_patch_test_failed(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [op("test", "/a", 2)])

    def test_test_root(self):
        self.assertEqual(apply_patch({"a": 1}, [op("test", "", {"a": 1})]), {"a": 1})

    def test_test_missing_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("test", "/a", 1)])

    def test_test_bool_is_not_number(self):
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [op("test", "/a", 1)])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [op("test", "/a", False)])

    def test_test_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [op("test", "/a", 1.0)]), {"a": 1})

    def test_test_key_order_irrelevant(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1, "y": 2}}, [op("test", "/a", {"y": 2, "x": 1})]),
            {"a": {"x": 1, "y": 2}},
        )


class TestJsonEqual(unittest.TestCase):
    def test_equal_and_unequal_values(self):
        self.assertTrue(json_equal(None, None))
        self.assertTrue(json_equal("a", "a"))
        self.assertTrue(json_equal([1, [2]], [1, [2]]))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))

    def test_huge_int_compared_with_float_does_not_overflow(self):
        self.assertFalse(json_equal(10 ** 400, 1.0))


class TestAtomicity(unittest.TestCase):
    def test_failure_midway_leaves_input_unchanged(self):
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = {"a": [1, 2], "b": {"c": 1}}
        ops = [op("add", "/a/-", 3), op("replace", "/b/c", 9), op("remove", "/missing")]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ops)
        self.assertEqual(doc, snapshot)

    def test_failing_test_rolls_back_earlier_ops(self):
        doc = {"a": 1}
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, [op("replace", "/a", 2), op("test", "/a", 1)])
        self.assertEqual(doc, {"a": 1})

    def test_result_is_new_object(self):
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [op("replace", "/a/b", 2)])
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(result, {"a": {"b": 2}})

    def test_operations_apply_in_order(self):
        result = apply_patch([], [op("add", "/-", 1), op("add", "/-", 2), op("replace", "/0", 3)])
        self.assertEqual(result, [3, 2])

    def test_empty_operations_returns_copy(self):
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_error_message_names_operation_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [op("add", "/a", 1), op("remove", "/zz")])
        self.assertIn("operation 1", str(ctx.exception))


class TestOperationValidation(unittest.TestCase):
    def test_operation_dataclass_accepted(self):
        result = apply_patch({}, [PatchOperation("add", "/a", 1)])
        self.assertEqual(result, {"a": 1})

    def test_dataclass_is_frozen(self):
        with self.assertRaises(Exception):
            PatchOperation("add", "/a", 1).path = "/b"

    def test_unknown_op_rejected(self):
        for name in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": name, "path": "", "value": 1}])

    def test_missing_op_or_path_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_value_required_for_add_replace_test(self):
        for name in ("add", "replace", "test"):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": name, "path": ""}])

    def test_unknown_record_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_record_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, 5: 2}])

    def test_record_must_be_mapping(self):
        for bad in ([("op", "add")], "add", None, 3):
            with self.subTest(record=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [bad])

    def test_path_must_be_string(self):
        for bad in (None, 1, ["a"], b"/a"):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": "add", "path": bad, "value": 1}])

    def test_operations_must_be_sequence(self):
        for bad in (None, "add", {"op": "add"}, 5):
            with self.subTest(operations=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, bad)

    def test_operations_tuple_accepted(self):
        self.assertEqual(apply_patch({}, (op("add", "/a", 1),)), {"a": 1})


class TestDocumentValidation(unittest.TestCase):
    def test_non_finite_float_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [op("add", "/a", bad)])
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": bad}, [])

    def test_non_json_types_rejected(self):
        for bad in ((1, 2), {1, 2}, object(), b"x"):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [op("add", "/a", bad)])

    def test_non_string_object_key_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({1: "a"}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("add", "/a", {2: "b"})])

    def test_list_inside_value_is_hashable_safe(self):
        # A list nested in a value must not crash validation (no set() on it).
        self.assertEqual(apply_patch({}, [op("add", "/a", [[1], {"b": [2]}])]), {"a": [[1], {"b": [2]}]})

    def test_huge_int_accepted_without_overflow(self):
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [op("add", "/a", big)]), {"a": big})

    def test_cycle_rejected(self):
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            apply_patch(cyclic, [])
        d = {}
        d["self"] = d
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [op("add", "/a", d)])

    def test_shared_non_cyclic_references_allowed(self):
        shared = [1]
        self.assertEqual(apply_patch({}, [op("add", "/a", [shared, shared])]), {"a": [[1], [1]]})

    def test_excessive_depth_rejected(self):
        deep = 0
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            apply_patch(deep, [])

    def test_scalar_document_patched_at_root(self):
        self.assertEqual(apply_patch(5, [op("test", "", 5), op("replace", "", None)]), None)

    def test_descend_into_scalar_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch(5, [op("test", "/a", 1)])


if __name__ == "__main__":
    unittest.main()
