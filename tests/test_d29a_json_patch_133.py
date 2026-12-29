import copy
import unittest

from repo_ready.d29a_json_patch_133 import (
    MAX_DEPTH,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        # ~1 must be decoded before ~0 so "~01" is "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_rejects_bad_tilde_escape(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 3, ["/a"], b"/a"):
            with self.subTest(pointer=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(bad)


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_json_values(self) -> None:
        for value in (None, True, 0, -(10**400), 1.5, "s", [], {}, {"a": [1, {"b": None}]}):
            with self.subTest(value=value):
                validate_json_value(value)

    def test_rejects_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(InvalidPatchError):
                    validate_json_value(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in ((1, 2), {1, 2}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(InvalidPatchError):
                    validate_json_value(value)

    def test_rejects_non_string_object_key(self) -> None:
        with self.assertRaises(InvalidPatchError):
            validate_json_value({1: "x"})

    def test_rejects_cycle_by_depth(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            validate_json_value(cyclic)

    def test_depth_limit_boundary(self) -> None:
        ok: list = []
        for _ in range(MAX_DEPTH - 1):
            ok = [ok]
        validate_json_value(ok)  # MAX_DEPTH containers in total
        too_deep = [ok]
        with self.assertRaises(InvalidPatchError):
            validate_json_value(too_deep)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 1.5))

    def test_null_and_empty_containers_are_distinct(self) -> None:
        self.assertFalse(json_equal(None, []))
        self.assertFalse(json_equal("", None))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(0, ""))

    def test_objects_ignore_order_arrays_do_not(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal({"a": 1}, [["a", 1]]))

    def test_nested_bool_vs_int(self) -> None:
        self.assertFalse(json_equal({"x": [True]}, {"x": [1]}))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(InvalidPatchError):
            json_equal({1, 2}, {1, 2})
        with self.assertRaises(InvalidPatchError):
            json_equal(float("nan"), float("nan"))


class TestPatchOperation(unittest.TestCase):
    def test_valid_operations(self) -> None:
        self.assertEqual(PatchOperation("add", "/a", 1).value, 1)
        self.assertEqual(PatchOperation("remove", "/a").value, None)
        self.assertEqual(PatchOperation("test", "", None).op, "test")

    def test_rejects_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, ["add"], 1):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation(op, "/a", 1)

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", ["/a"], 1)

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)

    def test_add_rejects_invalid_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", float("inf"))


class TestParsePatch(unittest.TestCase):
    def test_parses_list_and_tuple(self) -> None:
        ops = [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}]
        parsed = parse_patch(ops)
        self.assertEqual(parsed, parse_patch(tuple(ops)))
        self.assertEqual(parsed[0], PatchOperation("add", "/a", 1))
        self.assertEqual(parsed[1], PatchOperation("remove", "/b"))

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_sequence_patch(self) -> None:
        for bad in (None, {}, "ops", b"ops", {"op": "add"}, 3):
            with self.subTest(patch=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_patch(bad)

    def test_rejects_non_mapping_record(self) -> None:
        for bad in (["add", "/a", 1], None, "add", 7):
            with self.subTest(record=bad):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([bad])

    def test_rejects_missing_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove"}])

    def test_add_replace_test_require_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    parse_patch([{"op": op, "path": "/a"}])

    def test_null_value_is_given(self) -> None:
        parsed = parse_patch([{"op": "replace", "path": "/a", "value": None}])
        self.assertIsNone(parsed[0].value)

    def test_remove_rejects_value_member(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_rejects_unknown_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_rejects_unsupported_ops_with_index(self) -> None:
        for op in ("move", "copy", "Add", None, ["add"]):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError) as ctx:
                    parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": op, "path": "/a"}])
                self.assertIn("operation 1", str(ctx.exception))

    def test_rejects_non_string_member_name(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{1: "x", "op": "remove", "path": "/a"}])

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": 0}])

    def test_rejects_non_finite_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": float("nan")}])

    def test_rejects_huge_int_value_without_error(self) -> None:
        parsed = parse_patch([{"op": "add", "path": "/a", "value": 10**400}])
        self.assertEqual(parsed[0].value, 10**400)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_insert_positions(self) -> None:
        doc = {"l": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/0", "value": 0}])["l"], [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 3}])["l"], [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 3}])["l"], [1, 2, 3])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 3}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]),
            {"a/b": 1},
        )

    def test_add_rejects_bad_array_index(self) -> None:
        for bad in ("01", "+1", "-1", "1.0", " 1", "x", ""):
            with self.subTest(index=bad):
                with self.assertRaises(PatchApplicationError):
                    apply_patch({"l": []}, [{"op": "add", "path": "/l/" + bad, "value": 1}])


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]), {"l": [1, 3]})

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])

    def test_remove_dash_index_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 5}]), {"l": [5, 2]})

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertIsNone(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]))


class TestTestOperation(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, 2]}]), doc)

    def test_failing_test_raises(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_test_uses_json_equality(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": []}])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])


class TestApplyPatchAtomicity(unittest.TestCase):
    def test_input_document_not_mutated_on_success(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "replace", "path": "/a/1/b", "value": 3},
            {"op": "add", "path": "/a/-", "value": 4},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, {"b": 3}, 4]})

    def test_failure_leaves_input_unchanged_and_reports_index(self) -> None:
        doc = {"a": 1}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
                {"op": "add", "path": "/c", "value": 3},
            ])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, snapshot)

    def test_failure_does_not_return_partial_result(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [
                {"op": "add", "path": "/x", "value": 1},
                {"op": "test", "path": "/x", "value": 2},
            ])

    def test_result_does_not_alias_patch_value(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})

    def test_ops_applied_in_order(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/a"},
        ])
        self.assertEqual(result, {})


class TestApplyPatchInputValidation(unittest.TestCase):
    def test_invalid_document_rejected(self) -> None:
        for bad in ({1, 2}, (1,), float("nan"), {1: 2}):
            with self.subTest(document=bad):
                with self.assertRaises(InvalidPatchError):
                    apply_patch(bad, [])

    def test_invalid_patch_rejected_before_any_op(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [
                {"op": "remove", "path": "/a"},
                {"op": "move", "path": "/a"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_patch_must_be_sequence(self) -> None:
        for bad in (None, {}, "", {"op": "remove", "path": "/a"}):
            with self.subTest(patch=bad):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, bad)

    def test_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, None)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": 1, "a": [1, 2, 3]}
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/a/-", "value": {"k": "v"}},
            {"op": "test", "path": "/a/1", "value": 3},
        ]
        first = apply_patch(doc, patch)
        for _ in range(3):
            self.assertEqual(apply_patch(doc, patch), first)
        self.assertEqual(first, {"z": 1, "a": [2, 3, {"k": "v"}]})


if __name__ == "__main__":
    unittest.main()
