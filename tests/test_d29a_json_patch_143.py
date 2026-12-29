import unittest

from repo_ready.d29a_json_patch_143 import (
    MAX_DEPTH,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    PatchTestFailure,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_unescape_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)

    def test_non_str_pointer_rejected(self) -> None:
        for bad in (None, 0, ["/a"], b"/a"):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_and_float_compare_numerically(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal(10**400, 10**400))
        self.assertFalse(json_equal(10**400, 1.0))

    def test_null_and_containers(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, []))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_str_is_not_list(self) -> None:
        self.assertFalse(json_equal("ab", ["a", "b"]))


class TestPatchOperation(unittest.TestCase):
    def test_valid_records_build(self) -> None:
        op = PatchOperation("add", "/a", 1)
        self.assertEqual((op.op, op.path, op.value), ("add", "/a", 1))
        self.assertTrue(op.has_value)
        rm = PatchOperation("remove", "/a")
        self.assertFalse(rm.has_value)

    def test_none_is_a_valid_value(self) -> None:
        op = PatchOperation("replace", "/a", None)
        self.assertTrue(op.has_value)
        self.assertIsNone(op.value)

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "ADD", ""):
            with self.subTest(op=bad), self.assertRaises(InvalidPatchError):
                PatchOperation(bad, "/a", 1)

    def test_unhashable_op_rejected_with_invalid_error(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation(["add"], "/a", 1)

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                PatchOperation(op, "/a")

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)

    def test_remove_rejects_explicit_none_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", None)

    def test_non_json_value_rejected(self) -> None:
        bad_values = [{1, 2}, (1, 2), b"x", object(), float("nan"), float("inf"), {1: "x"}]
        for bad in bad_values:
            with self.subTest(value=repr(bad)[:30]), self.assertRaises(InvalidPatchError):
                PatchOperation("add", "/a", bad)

    def test_nested_bad_value_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", {"x": [1, {2}]})

    def test_cycle_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", cyc)

    def test_too_deep_value_rejected(self) -> None:
        deep: object = 0
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", deep)

    def test_bad_path_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "a", 1)


class TestParsePatch(unittest.TestCase):
    def test_parses_list_of_mappings(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": None}])
        self.assertEqual(ops[0], PatchOperation("remove", "/a"))
        self.assertEqual(ops[1], PatchOperation("add", "/b", None))

    def test_empty_patch_is_empty_tuple(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_non_list_patch_rejected(self) -> None:
        for bad in (None, {}, "ops", 3, {"op": "add"}):
            with self.subTest(patch=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_non_mapping_record_rejected(self) -> None:
        for bad in ([["add", "/a", 1]], ["add"], [None]):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_missing_op_or_path_rejected(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_non_str_key_in_record_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 3: 4}])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b", "value": 1}])
        self.assertIn("operation 1", str(ctx.exception))


class TestAddRemoveReplace(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_insert_middle(self) -> None:
        out = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(out, {"a": [1, 2, 3]})

    def test_add_array_append_with_dash(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(out, {"a": [1, 2]})

    def test_add_array_at_length_index_appends(self) -> None:
        out = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_array_past_end_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_under_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_remove_missing_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_replace_member_and_element(self) -> None:
        out = apply_patch({"a": 1, "b": [1, 2]}, [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ])
        self.assertEqual(out, {"a": "x", "b": [None, 2]})

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1.0]}]), {"a": [1]})

    def test_failing_test_raises_with_index(self) -> None:
        with self.assertRaises(PatchTestFailure) as ctx:
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 1}, {"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 1)

    def test_test_bool_vs_int_fails(self) -> None:
        with self.assertRaises(PatchTestFailure):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_test_null_matches_null_only(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(PatchTestFailure):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_array_element(self) -> None:
        apply_patch({"a": [{"k": "v"}]}, [{"op": "test", "path": "/a/0/k", "value": "v"}])

    def test_test_root(self) -> None:
        apply_patch([1, 2], [{"op": "test", "path": "", "value": [1, 2]}])
        with self.assertRaises(PatchTestFailure):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [2, 1]}])

    def test_test_missing_member_is_application_error_not_failure(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertNotIsInstance(ctx.exception, PatchTestFailure)


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = {"a": [1, 2], "b": {"c": 1}}
        ops = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 9},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch(doc, ops)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchTestFailure):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 99},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        out = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(out, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_inserted_value_is_copied(self) -> None:
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_operation_values_are_not_aliased_across_applications(self) -> None:
        op = PatchOperation("add", "/a", [])
        first = apply_patch({}, [op])
        first["a"].append(1)
        self.assertEqual(apply_patch({}, [op]), {"a": []})


class TestInputValidation(unittest.TestCase):
    def test_empty_operations_return_copy(self) -> None:
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)

    def test_empty_tuple_operations_accepted(self) -> None:
        self.assertEqual(apply_patch([], ()), [])

    def test_operations_must_be_list_or_tuple(self) -> None:
        for bad in (None, "ops", b"ops", {"op": "remove"}, 0, False):
            with self.subTest(ops=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, bad)

    def test_mixed_operation_objects_and_mappings(self) -> None:
        out = apply_patch({}, [PatchOperation("add", "/a", 1), {"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(out, {"a": 1, "b": 2})

    def test_bad_operation_item_rejected(self) -> None:
        for bad in ("add", None, ["add", "/a"]):
            with self.subTest(item=bad), self.assertRaises(InvalidPatchError):
                apply_patch({}, [bad])

    def test_bad_document_types_rejected(self) -> None:
        bad_docs = [{1, 2}, (1,), b"x", object(), float("nan"), {"a": float("inf")}, {1: 2}]
        for bad in bad_docs:
            with self.subTest(doc=repr(bad)[:30]), self.assertRaises(InvalidPatchError):
                apply_patch(bad, [])

    def test_document_cycle_rejected(self) -> None:
        cyc: dict = {}
        cyc["self"] = cyc
        with self.assertRaises(InvalidPatchError):
            apply_patch(cyc, [])

    def test_document_too_deep_rejected(self) -> None:
        deep: object = 0
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(InvalidPatchError):
            apply_patch(deep, [])

    def test_boundary_depth_accepted(self) -> None:
        deep: object = 0
        for _ in range(MAX_DEPTH):
            deep = [deep]
        self.assertEqual(apply_patch(deep, []), deep)

    def test_big_int_values_pass_without_conversion(self) -> None:
        big = 10**400
        out = apply_patch({}, [{"op": "add", "path": "/n", "value": big}])
        self.assertEqual(out, {"n": big})

    def test_bad_index_tokens_rejected(self) -> None:
        for path in ("/01", "/-1", "/+1", "/1.0", "/ 1", "/x"):
            with self.subTest(path=path), self.assertRaises(PatchApplicationError):
                apply_patch([1, 2], [{"op": "replace", "path": path, "value": 0}])

    def test_descend_into_scalar_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(InvalidPatchError, JsonPatchError))
        self.assertTrue(issubclass(InvalidPatchError, ValueError))
        self.assertTrue(issubclass(PatchTestFailure, PatchApplicationError))
        self.assertTrue(issubclass(PatchApplicationError, JsonPatchError))


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        ops = [
            {"op": "add", "path": "/list/-", "value": {"k": 1}},
            {"op": "add", "path": "/z", "value": 0},
            {"op": "remove", "path": "/list/0"},
        ]
        doc = {"list": [1], "a": 2}
        first = apply_patch(doc, ops)
        self.assertEqual(list(first.keys()), ["list", "a", "z"])
        self.assertEqual(first, apply_patch(doc, ops))

    def test_operations_apply_in_given_order(self) -> None:
        out = apply_patch({"a": 1}, [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 2},
        ])
        self.assertEqual(out, {"a": 2})
        with self.assertRaises(PatchTestFailure):
            apply_patch({"a": 1}, [
                {"op": "test", "path": "/a", "value": 2},
                {"op": "replace", "path": "/a", "value": 2},
            ])


if __name__ == "__main__":
    unittest.main()
