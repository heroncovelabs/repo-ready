import math
import unittest

from repo_ready.d30b_json_patch_143 import (
    MISSING,
    SUPPORTED_OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_str_pointer_rejected(self) -> None:
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        doc = {"a": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )
        self.assertEqual(doc, {"a": 1})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_list_element_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3]
        )

    def test_add_list_dash_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value_is_a_value(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/x", "value": None}]), {"x": None}
        )

    def test_add_list_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_add_into_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_added_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_list_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_list_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_whole_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 1}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_list_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2]
        )

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_list_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_replace_root_of_empty_document(self) -> None:
        self.assertEqual(apply_patch(None, [{"op": "replace", "path": "", "value": 7}]), 7)


class TestTestOperation(unittest.TestCase):
    def test_matching_value_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_mismatch_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_bool_is_not_equal_to_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_int_equals_float_of_same_value(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_root_test(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])


class TestJsonEqual(unittest.TestCase):
    def test_type_strictness(self) -> None:
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertTrue(json_equal(2, 2.0))
        self.assertTrue(json_equal({"a": [None]}, {"a": [None]}))


class TestAtomicity(unittest.TestCase):
    def test_failure_in_later_operation_leaves_input_unchanged(self) -> None:
        doc = {"a": {"b": [1]}}
        snapshot = {"a": {"b": [1]}}
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 2},
            {"op": "remove", "path": "/a/b/0"},
            {"op": "test", "path": "/a/b", "value": [1]},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})

    def test_invalid_patch_detected_before_any_operation(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": ""}])
        self.assertEqual(doc, {"a": 1})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_patch_on_scalar_document(self) -> None:
        self.assertEqual(apply_patch(5, []), 5)

    def test_empty_containers_as_documents(self) -> None:
        self.assertEqual(apply_patch({}, []), {})
        self.assertEqual(apply_patch([], []), [])

    def test_empty_string_key_is_valid(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_large_integer_values_are_preserved(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/n", "value": big}]), {"n": big})

    def test_huge_list_index_rejected_without_overflow(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/" + "9" * 5000, "value": 0}])

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_deep_nesting_within_limit(self) -> None:
        nested: list = []
        for _ in range(100):
            nested = [nested]
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": nested}])["x"], nested)

    def test_nesting_beyond_limit_rejected(self) -> None:
        nested: list = []
        for _ in range(1000):
            nested = [nested]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x", "value": nested}])


class TestMalformedRecords(unittest.TestCase):
    def assertInvalid(self, patch: object) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch(patch)

    def test_patch_must_be_list(self) -> None:
        for bad in (None, {}, (), "add", {"op": "add", "path": "", "value": 1}):
            with self.subTest(patch=bad):
                self.assertInvalid(bad)

    def test_record_must_be_dict(self) -> None:
        for bad in (None, [], "add", 1, ["add", "", 1]):
            with self.subTest(record=bad):
                self.assertInvalid([bad])

    def test_missing_op_or_path(self) -> None:
        self.assertInvalid([{"path": "", "value": 1}])
        self.assertInvalid([{"op": "test", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_str_record_key_rejected(self) -> None:
        self.assertInvalid([{1: "x", "op": "add", "path": "", "value": 1}])

    def test_unsupported_op_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", None, ["add"]):
            with self.subTest(op=op):
                self.assertInvalid([{"op": op, "path": "", "value": 1}])

    def test_path_must_be_str(self) -> None:
        for path in (None, 1, ["a"], b"/a"):
            with self.subTest(path=path):
                self.assertInvalid([{"op": "add", "path": path, "value": 1}])

    def test_bad_pointer_in_record(self) -> None:
        self.assertInvalid([{"op": "add", "path": "a", "value": 1}])
        self.assertInvalid([{"op": "remove", "path": "/a~"}])

    def test_add_replace_test_require_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                self.assertInvalid([{"op": op, "path": ""}])

    def test_remove_must_not_have_value(self) -> None:
        self.assertInvalid([{"op": "remove", "path": "/a", "value": None}])

    def test_non_json_value_rejected(self) -> None:
        bad_values = [(1, 2), {1, 2}, object(), b"x", float("nan"), float("inf"), {1: "x"}]
        for value in bad_values:
            with self.subTest(value=value):
                self.assertInvalid([{"op": "add", "path": "", "value": value}])

    def test_nested_non_json_value_rejected(self) -> None:
        self.assertInvalid([{"op": "add", "path": "", "value": {"a": [1, {2}]}}])

    def test_cyclic_value_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        self.assertInvalid([{"op": "add", "path": "", "value": cyclic}])

    def test_error_names_record_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "nope", "path": ""}])
        self.assertIn("record 1", str(ctx.exception))

    def test_non_json_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1,)}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": math.nan}, [])

    def test_non_list_patch_to_apply_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "", "value": 1})


class TestPatchOperation(unittest.TestCase):
    def test_supported_operations(self) -> None:
        self.assertEqual(SUPPORTED_OPERATIONS, ("add", "remove", "replace", "test"))

    def test_remove_default_value_is_missing(self) -> None:
        self.assertIs(PatchOperation(op="remove", path="/a").value, MISSING)

    def test_dataclass_validates_on_construction(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="copy", path="/a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path=1, value=1)

    def test_dataclass_is_frozen(self) -> None:
        operation = PatchOperation(op="test", path="", value=1)
        with self.assertRaises(AttributeError):
            operation.op = "add"  # type: ignore[misc]

    def test_parse_patch_accepts_built_operations(self) -> None:
        operations = parse_patch([PatchOperation(op="add", path="/a", value=1)])
        self.assertEqual(operations, (PatchOperation(op="add", path="/a", value=1),))
        self.assertEqual(apply_patch({}, list(operations)), {"a": 1})

    def test_parse_patch_preserves_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "add", "path": "/a", "value": 1},
            ]
        )
        self.assertEqual([o.path for o in operations], ["/b", "/a"])
        self.assertIsInstance(operations, tuple)


if __name__ == "__main__":
    unittest.main()
