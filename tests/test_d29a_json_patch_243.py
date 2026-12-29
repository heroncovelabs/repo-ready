import copy
import unittest

from repo_ready.d29a_json_patch_243 import (
    SUPPORTED_OPS,
    InvalidPatchError,
    JsonPatchError,
    Operation,
    PatchApplyError,
    PatchTestError,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class ParsePointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer), self.assertRaises(InvalidPatchError):
                parse_pointer(pointer)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class ParsePatchTests(unittest.TestCase):
    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_parses_all_ops_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": None},
                {"op": "test", "path": "/d", "value": [1, {"x": True}]},
            ]
        )
        self.assertEqual(
            [o.op for o in ops], ["add", "remove", "replace", "test"]
        )
        self.assertEqual(ops[0], Operation("add", "/a", 1))
        self.assertEqual(ops[1], Operation("remove", "/b", None))
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(parse_patch(({"op": "remove", "path": "/a"},)),
                         (Operation("remove", "/a"),))

    def test_patch_must_be_list(self) -> None:
        for bad in ({}, "x", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_record_must_be_object(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([["add", "/a", 1]])

    def test_unsupported_or_missing_op(self) -> None:
        for record in (
            {"path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": 5, "path": "/a", "value": 1},
            {"op": None, "path": "/a", "value": 1},
        ):
            with self.subTest(record=record), self.assertRaises(InvalidPatchError):
                parse_patch([record])

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove"}])

    def test_invalid_path_reports_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/ok"}, {"op": "remove", "path": "x"}])
        self.assertIn("operation 1", str(ctx.exception))

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": 3}])

    def test_value_required_for_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_remove_rejects_value_and_unknown_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_json_values_rejected(self) -> None:
        bad_values = [
            float("nan"),
            float("inf"),
            {1: "non-string key"},
            {"a": object()},
            (1, 2),
            {"a": {1, 2}},
        ]
        for value in bad_values:
            with self.subTest(value=value), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_value_is_copied_from_input(self) -> None:
        source = {"k": [1]}
        ops = parse_patch([{"op": "add", "path": "/a", "value": source}])
        source["k"].append(2)
        self.assertEqual(ops[0].value, {"k": [1]})


class AddTests(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_insert_middle_start_and_end(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": "x"}]),
                         {"l": [1, "x", 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/0", "value": "x"}]),
                         {"l": ["x", 1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/3", "value": "x"}]),
                         {"l": [1, 2, 3, "x"]})

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch({"l": []}, [{"op": "add", "path": "/l/-", "value": 1}]),
                         {"l": [1]})

    def test_add_array_index_beyond_end_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_to_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class RemoveTests(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]),
                         {"l": [1, 3]})

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": []}, [{"op": "remove", "path": "/l/0"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class ReplaceTests(unittest.TestCase):
    def test_replace_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
                         {"a": 5})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 0}]),
                         {"l": [0, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "s"}]), "s")

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_dash_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])


class TestOpTests(unittest.TestCase):
    def test_passing_tests(self) -> None:
        doc = {"a": {"b": [1, "x", None]}, "t": True, "f": 1.0}
        patch = [
            {"op": "test", "path": "/a/b", "value": [1, "x", None]},
            {"op": "test", "path": "/a/b/0", "value": 1},
            {"op": "test", "path": "/f", "value": 1},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(PatchTestError):
            apply_patch({"t": 0}, [{"op": "test", "path": "/t", "value": False}])

    def test_type_mismatch_fails(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": []}])

    def test_nested_mismatch_fails(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2, 3]}])
        with self.assertRaises(PatchTestError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 1}}])

    def test_missing_member_fails_test(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_root_test_mismatch_fails(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 2}}])

    def test_array_index_test_mismatch(self) -> None:
        with self.assertRaises(PatchTestError):
            apply_patch({"l": [1]}, [{"op": "test", "path": "/l/0", "value": 2}])

    def test_test_error_is_patch_apply_error(self) -> None:
        self.assertTrue(issubclass(PatchTestError, PatchApplyError))
        self.assertTrue(issubclass(PatchApplyError, JsonPatchError))
        self.assertTrue(issubclass(InvalidPatchError, ValueError))


class AtomicityTests(unittest.TestCase):
    def test_failure_leaves_original_untouched(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchTestError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_reports_operation_index(self) -> None:
        with self.assertRaises(PatchApplyError) as ctx:
            apply_patch({"a": 1}, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertIn("operation 1", str(ctx.exception))
        self.assertIsInstance(ctx.exception, PatchApplyError)

    def test_failure_type_preserved_for_test_op(self) -> None:
        with self.assertRaises(PatchTestError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertIn("operation 0", str(ctx.exception))

    def test_invalid_patch_does_not_touch_document(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "bogus", "path": "/c"}])
        self.assertEqual(doc, {"a": 1})

    def test_returned_document_is_independent(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        result["a"].append(3)
        self.assertEqual(doc, {"a": [1]})

    def test_value_not_aliased_into_result(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class EdgeCaseTests(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_empty_key_is_a_valid_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_escaped_keys(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1},
                                  {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(result, {"a/b": 1, "m~n": 2})

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchApplyError):
            apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/01", "value": 0}])

    def test_non_numeric_index_rejected(self) -> None:
        for token in ("x", "-1", "", "1.0", "+1"):
            with self.subTest(token=token), self.assertRaises(PatchApplyError):
                apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/" + token, "value": 0}])

    def test_scalar_root_add_and_test(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)
        self.assertEqual(apply_patch(5, [{"op": "replace", "path": "", "value": None}]), None)

    def test_deterministic_repeated_runs(self) -> None:
        doc = {"l": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/l/0"}, {"op": "add", "path": "/l/-", "value": 4}]
        self.assertEqual(apply_patch(doc, patch), apply_patch(doc, patch))
        self.assertEqual(apply_patch(doc, patch), {"l": [2, 3, 4]})

    def test_all_errors_are_json_patch_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "not a list")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])


if __name__ == "__main__":
    unittest.main()
