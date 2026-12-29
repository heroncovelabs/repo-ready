import copy
import unittest

from repo_ready.d29a_json_patch_063 import (
    SUPPORTED_OPS,
    JSONPatchError,
    PatchApplicationError,
    PatchOperation,
    PatchValidationError,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


def doc() -> dict:
    return {"a": {"b": [1, 2, {"c": "x"}]}, "k~/": True, "n": None}


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_escapes_are_decoded_in_order(self) -> None:
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/~0~1"), ("~/",))

    def test_empty_token_is_legal(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for bad in ("/~2", "/~", "/a~"):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                parse_pointer(bad)

    def test_non_str_pointer_rejected(self) -> None:
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                parse_pointer(bad)


class TestJsonEqual(unittest.TestCase):
    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(True, True))

    def test_int_equals_float(self) -> None:
        self.assertTrue(json_equal(1, 1.0))

    def test_none_and_containers(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal([], {}))

    def test_large_ints_compare_exactly(self) -> None:
        big = 10**400
        self.assertTrue(json_equal(big, 10**400))
        self.assertFalse(json_equal(big, big + 1))


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        self.assertEqual(op.op, "remove")

    def test_add_accepts_none_value(self) -> None:
        op = PatchOperation(op="add", path="/a", value=None)
        self.assertIsNone(op.value)

    def test_is_frozen(self) -> None:
        op = PatchOperation(op="add", path="/a", value=1)
        with self.assertRaises(Exception):
            op.path = "/b"  # type: ignore[misc]

    def test_unsupported_op_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="move", path="/a", value=1)

    def test_non_str_op_rejected_before_comparison(self) -> None:
        for bad in (["add"], None, 1):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                PatchOperation(op=bad, path="/a", value=1)

    def test_non_str_path_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="add", path=["/a"], value=1)

    def test_bad_pointer_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="add", path="a", value=1)

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(PatchValidationError):
                PatchOperation(op=op, path="/a")

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="remove", path="/a", value=1)

    def test_non_json_value_rejected(self) -> None:
        for bad in (object(), {1, 2}, (1, 2), b"x", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                PatchOperation(op="add", path="/a", value=bad)

    def test_nested_non_json_value_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="add", path="/a", value=[{"k": {1, 2}}])

    def test_non_str_object_key_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="add", path="/a", value={1: "x"})

    def test_deep_nesting_rejected_not_recursion_error(self) -> None:
        value: list = []
        for _ in range(2000):
            value = [value]
        with self.assertRaises(PatchValidationError):
            PatchOperation(op="add", path="/a", value=value)

    def test_supported_ops_constant(self) -> None:
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_noop(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(apply_patch({"a": 1}, []), {"a": 1})

    def test_parses_records_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/x", "value": 1},
                {"op": "remove", "path": "/y"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="add", path="/x", value=1),
                PatchOperation(op="remove", path="/y"),
            ),
        )

    def test_accepts_patch_operation_instances(self) -> None:
        op = PatchOperation(op="remove", path="/y")
        self.assertEqual(parse_patch([op]), (op,))

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "add"}, "add", None, 3):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                parse_patch(bad)

    def test_record_must_be_mapping(self) -> None:
        for bad in (["add", "/a", 1], "add", None, 1):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                parse_patch([bad])

    def test_missing_members_rejected(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                parse_patch([bad])

    def test_unknown_members_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_non_str_member_names_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "remove", "path": "/a", 1: "x"}])

    def test_unsupported_op_names_index(self) -> None:
        with self.assertRaises(PatchValidationError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "move", "path": "/a"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_unhashable_op_value_does_not_crash(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])

    def test_non_str_path_in_record_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            parse_patch([{"op": "add", "path": 3, "value": 1}])

    def test_record_with_list_value_type_is_fine(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/a", "value": [[1], {"k": []}]}])
        self.assertEqual(ops[0].value, [[1], {"k": []}])


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})

    def test_add_overwrites_existing_member(self) -> None:
        out = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}])
        self.assertEqual(out, {"a": 2})

    def test_add_array_insert_at_index(self) -> None:
        out = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2, 3])

    def test_add_array_append_with_dash(self) -> None:
        out = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_array_at_length_is_allowed(self) -> None:
        out = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(out, [1, 2])

    def test_add_array_past_length_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_array_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/01", "value": 2}])

    def test_add_array_negative_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/-1", "value": 2}])

    def test_add_array_non_ascii_digit_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/\u0661", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_under_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_under_scalar_parent_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_nested(self) -> None:
        out = apply_patch({"a": {}}, [{"op": "add", "path": "/a/b", "value": [1]}])
        self.assertEqual(out, {"a": {"b": [1]}})

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_array_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_null_valued_member(self) -> None:
        self.assertEqual(apply_patch({"n": None}, [{"op": "remove", "path": "/n"}]), {})


class TestReplaceOperation(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_past_end_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "s"}]), "s")


class TestTestOperation(unittest.TestCase):
    def test_passing_test_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_failing_test_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_vs_int_strict(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_int_vs_float_equal(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_null(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        apply_patch([1], [{"op": "test", "path": "", "value": [1]}])
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        original = doc()
        snapshot = copy.deepcopy(original)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 4},
            {"op": "replace", "path": "/n", "value": "ok"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchApplicationError):
            apply_patch(original, patch)
        self.assertEqual(original, snapshot)

    def test_failure_error_names_operation(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "test", "path": "/a", "value": 2}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_validation_failure_runs_nothing(self) -> None:
        original = {"a": 1}
        with self.assertRaises(PatchValidationError):
            apply_patch(original, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(original, {"a": 1})

    def test_success_does_not_mutate_input(self) -> None:
        original = doc()
        snapshot = copy.deepcopy(original)
        out = apply_patch(original, [{"op": "add", "path": "/a/b/-", "value": 4}])
        self.assertEqual(original, snapshot)
        self.assertEqual(out["a"]["b"][-1], 4)

    def test_result_does_not_alias_patch_value(self) -> None:
        value = {"x": [1]}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        out["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_sequential_ops_see_prior_changes(self) -> None:
        out = apply_patch(
            {"a": []},
            [
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/a/0"},
                {"op": "test", "path": "/a/0", "value": 2},
            ],
        )
        self.assertEqual(out, {"a": [2]})


class TestDocumentValidation(unittest.TestCase):
    def test_document_non_json_rejected(self) -> None:
        for bad in ({1, 2}, object(), (1,), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                apply_patch(bad, [])

    def test_document_non_str_key_rejected(self) -> None:
        with self.assertRaises(PatchValidationError):
            apply_patch({("k",): 1}, [])

    def test_scalar_document_accepted(self) -> None:
        self.assertEqual(apply_patch(5, []), 5)
        self.assertIsNone(apply_patch(None, []))

    def test_large_int_document_accepted(self) -> None:
        big = 10**5000
        self.assertEqual(apply_patch(big, []), big)

    def test_patch_argument_type_checked(self) -> None:
        for bad in (None, {}, "x"):
            with self.subTest(bad=bad), self.assertRaises(PatchValidationError):
                apply_patch({}, bad)

    def test_all_errors_are_json_patch_errors(self) -> None:
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "bogus", "path": ""}])
        with self.assertRaises(JSONPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        patch = [
            {"op": "add", "path": "/z", "value": [1, {"b": 2, "a": 1}]},
            {"op": "replace", "path": "/a/b/0", "value": 7},
        ]
        first = apply_patch(doc(), patch)
        second = apply_patch(doc(), patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first.keys()), list(second.keys()))


if __name__ == "__main__":
    unittest.main()
