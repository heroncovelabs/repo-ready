import copy
import math
import unittest

from repo_ready.d29a_json_patch_163 import (
    MISSING,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_empty_token_is_empty_key(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_unescapes_tilde_one_then_tilde_zero(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)

    def test_rejects_non_str(self) -> None:
        for bad in (None, 0, ["/a"], b"/a"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_parses_all_ops(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "replace", "path": "/b", "value": None},
                {"op": "test", "path": "/b", "value": False},
            ]
        )
        self.assertEqual([o.op for o in ops], ["add", "remove", "replace", "test"])
        self.assertIs(ops[2].value, None)
        self.assertIs(ops[1].value, MISSING)

    def test_accepts_patch_operation_objects(self) -> None:
        ops = parse_patch([PatchOperation("add", "/x", [1])])
        self.assertEqual(ops, (PatchOperation("add", "/x", [1]),))

    def test_rejects_non_sequence_patch(self) -> None:
        for bad in ({"op": "add"}, "abc", b"abc", None, 3):
            with self.subTest(patch=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (["add", "/a"], "add", None, 1):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(InvalidPatchError, "operation 1"):
            parse_patch([{"op": "test", "path": "/a", "value": 1}, {"op": "test", "path": "/a"}])

    def test_rejects_missing_op_or_path(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_rejects_non_str_op_and_path(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": 1, "path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": ["/a"], "value": 1}])

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", "_test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a", "value": 1}])

    def test_rejects_unknown_member(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: "x"}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_value_forbidden_for_remove(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_rejects_non_json_value(self) -> None:
        bad_values = [{1, 2}, (1, 2), object(), b"x", float("nan"), float("inf"), {1: "x"}]
        for bad in bad_values:
            with self.subTest(value=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])

    def test_rejects_nested_non_json_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": [1, {"k": {2}}]}])

    def test_huge_int_value_is_accepted_without_float_conversion(self) -> None:
        big = 10**400
        ops = parse_patch([{"op": "test", "path": "/a", "value": big}])
        self.assertEqual(ops[0].value, big)

    def test_invalid_path_in_record(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "a"}])

    def test_patch_operation_validates_itself(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("nope", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", float("nan"))
        with self.assertRaises(InvalidPatchError):
            PatchOperation(1, "/a", 1)

    def test_patch_operation_is_frozen(self) -> None:
        op = PatchOperation("add", "/a", 1)
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]


class TestJsonEqual(unittest.TestCase):
    def test_bool_never_equals_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_numbers_compare_by_value(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 2))

    def test_null_only_equals_null(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, ""))

    def test_containers(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal("1", 1))

    def test_huge_int_compared_without_overflow(self) -> None:
        self.assertTrue(json_equal(10**400, 10**400))
        self.assertFalse(json_equal(10**400, 10**399))


class TestApplyPatchOps(unittest.TestCase):
    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_add_array_element_inserts(self) -> None:
        result = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2, 3]})

    def test_add_array_dash_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_index_equal_to_length_appends(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_root_is_error(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_test_success_leaves_document(self) -> None:
        doc = {"a": [1, {"b": True}]}
        result = apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": True}])
        self.assertEqual(result, doc)

    def test_test_uses_json_equality(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_root(self) -> None:
        apply_patch([1], [{"op": "test", "path": "", "value": [1]}])
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"a": []},
            [
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/a/0"},
                {"op": "replace", "path": "/a/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": [9]})

    def test_nested_path(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        result = apply_patch(doc, [{"op": "replace", "path": "/a/b/0/c", "value": 2}])
        self.assertEqual(result, {"a": {"b": [{"c": 2}]}})

    def test_patch_value_is_copied_not_aliased(self) -> None:
        value = [1]
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(value, [1])

    def test_document_numbers_preserved(self) -> None:
        big = 10**400
        self.assertEqual(apply_patch({"n": big}, [{"op": "test", "path": "/n", "value": big}]), {"n": big})


class TestApplyPatchErrors(unittest.TestCase):
    def assertFails(self, doc, patch) -> None:  # type: ignore[no-untyped-def]
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, patch)

    def test_missing_parent(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_key(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_key(self) -> None:
        self.assertFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_test_missing_key(self) -> None:
        self.assertFails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_array_index_out_of_range(self) -> None:
        self.assertFails([1], [{"op": "replace", "path": "/1", "value": 2}])
        self.assertFails([1], [{"op": "remove", "path": "/1"}])
        self.assertFails([1], [{"op": "test", "path": "/1", "value": 1}])
        self.assertFails([1], [{"op": "add", "path": "/2", "value": 1}])

    def test_array_dash_not_valid_for_read_ops(self) -> None:
        self.assertFails([1], [{"op": "remove", "path": "/-"}])
        self.assertFails([1], [{"op": "replace", "path": "/-", "value": 1}])
        self.assertFails([1], [{"op": "test", "path": "/-", "value": 1}])

    def test_invalid_array_index_forms(self) -> None:
        for bad in ("01", "-1", "1.0", "x", " 1", "\u0661"):
            with self.subTest(index=bad):
                self.assertFails([1, 2], [{"op": "remove", "path": "/" + bad}])
                self.assertFails([1, 2], [{"op": "add", "path": "/" + bad, "value": 0}])

    def test_descend_into_scalar(self) -> None:
        self.assertFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertFails({"a": "xy"}, [{"op": "remove", "path": "/a/0"}])

    def test_failed_test_op(self) -> None:
        self.assertFails({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_document_unchanged_on_failure_after_partial_success(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 99},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_patch_does_not_leak_partial_result(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchApplicationError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "test", "path": "/a", "value": 1}])
        self.assertEqual(doc, {"a": 1})

    def test_errors_are_json_patch_errors(self) -> None:
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(PatchApplicationError, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_invalid_patch_raises_before_touching_document(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(doc, {"a": 1})

    def test_invalid_patch_type(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, {"op": "add"})
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)


class TestApplyPatchDocumentValidation(unittest.TestCase):
    def test_document_must_be_json(self) -> None:
        for bad in ({1, 2}, (1, 2), object(), {1: "x"}):
            with self.subTest(document=bad), self.assertRaises(TypeError):
                apply_patch(bad, [])

    def test_document_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), math.inf, [-math.inf]):
            with self.subTest(document=bad), self.assertRaises(ValueError):
                apply_patch(bad, [])

    def test_document_scalar_roots_allowed(self) -> None:
        for doc in (None, True, 0, 1.5, "s", []):
            with self.subTest(document=doc):
                self.assertEqual(apply_patch(doc, []), doc)


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": [1, 2], "a": {"k": None}}
        patch = [
            {"op": "add", "path": "/m", "value": {"x": 1}},
            {"op": "remove", "path": "/z/0"},
            {"op": "test", "path": "/a/k", "value": None},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
