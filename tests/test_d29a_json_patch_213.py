import copy
import unittest

from repo_ready.d29a_json_patch_213 import (
    MAX_DEPTH,
    MISSING,
    JsonPatchError,
    JsonPointerError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_bad_escape(self) -> None:
        for bad in ("/~", "/~2", "/a~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(bad)

    def test_rejects_non_str(self) -> None:
        for bad in (None, 1, b"/a", ["/a"]):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(bad)


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_json_types(self) -> None:
        validate_json_value({"a": [1, 2.5, "x", True, None, {}]})
        validate_json_value(10**400)
        validate_json_value([])

    def test_rejects_non_finite_float(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(bad)

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json_value({1: "x"})

    def test_rejects_unsupported_type(self) -> None:
        for bad in ({1, 2}, (1, 2), b"x", object()):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(bad)

    def test_rejects_cycles(self) -> None:
        d: dict = {}
        d["self"] = d
        with self.assertRaises(JsonPatchError):
            validate_json_value(d)
        lst: list = []
        lst.append(lst)
        with self.assertRaises(JsonPatchError):
            validate_json_value(lst)

    def test_rejects_too_deep(self) -> None:
        value: object = 0
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(JsonPatchError):
            validate_json_value(value)

    def test_shared_but_acyclic_is_accepted(self) -> None:
        shared = [1]
        validate_json_value({"a": shared, "b": shared})


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, MISSING)

    def test_null_value_is_a_real_value(self) -> None:
        op = PatchOperation("add", "/a", None)
        self.assertIsNone(op.value)

    def test_rejects_unknown_op(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=bad):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(bad, "/a", 1)

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", None, 1)

    def test_rejects_bad_pointer(self) -> None:
        with self.assertRaises(JsonPointerError):
            PatchOperation("add", "a", 1)

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    PatchOperation(op, "/a")

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("remove", "/a", 1)

    def test_value_validated(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation("add", "/a", float("nan"))


class TestParsePatch(unittest.TestCase):
    def test_parses_mappings(self) -> None:
        ops = parse_patch([
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
        ])
        self.assertEqual(ops, (
            PatchOperation("add", "/a", 1),
            PatchOperation("remove", "/b"),
        ))

    def test_accepts_operation_instances(self) -> None:
        op = PatchOperation("test", "/a", None)
        self.assertEqual(parse_patch((op,)), (op,))

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_sequence(self) -> None:
        for bad in (None, {}, "ops", 0, False):
            with self.subTest(patch=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch(bad)

    def test_rejects_non_mapping_entry(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([["add", "/a", 1]])

    def test_rejects_missing_op_or_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "value": 1}])

    def test_rejects_unknown_member(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "extra": 2}])

    def test_rejects_from_member_for_unsupported_move(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "move", "from": "/a", "path": "/b"}])

    def test_rejects_non_str_member_key(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{1: "x", "op": "add", "path": "/a", "value": 1}])

    def test_rejects_value_for_remove(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])

    def test_rejects_missing_value_for_add(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a"}])

    def test_rejects_unhashable_op_without_type_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": ["add"], "path": "/a", "value": 1}])


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
                         {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
                         {"a": 9})

    def test_add_array_middle(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 3]}, [{"op": "add", "path": "/l/1", "value": 2}]),
                         {"l": [1, 2, 3]})

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]),
                         {"l": [1, 2]})

    def test_add_array_index_equal_to_length(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_add_under_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_under_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_rejects_leading_zero_index(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch([1], [{"op": "add", "path": "/01", "value": 2}])

    def test_add_rejects_negative_or_non_digit_index(self) -> None:
        for bad in ("-1", "+1", "x", " 1", "١"):
            with self.subTest(index=bad):
                with self.assertRaises(JsonPointerError):
                    apply_patch([1], [{"op": "add", "path": "/" + bad, "value": 2}])

    def test_add_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
                         {"b": 2})

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_nested(self) -> None:
        self.assertEqual(apply_patch({"a": {"b": 1, "c": 2}}, [{"op": "remove", "path": "/a/b"}]),
                         {"a": {"c": 2}})


class TestApplyReplace(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]),
                         {"a": 2})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]),
                         [1, 9])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")


class TestApplyTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": "x"}]},
                                     [{"op": "test", "path": "/a/1/b", "value": "x"}]),
                         {"a": [1, {"b": "x"}]})

    def test_failing_test_raises_specific_error(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_bool_does_not_match_int(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_null_matches_only_null(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": ""}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_number_compares_by_value(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_string_is_not_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_deep_structures(self) -> None:
        apply_patch({"a": [{"b": [1, None]}]},
                    [{"op": "test", "path": "", "value": {"a": [{"b": [1, None]}]}}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": [1]}, [{"op": "test", "path": "", "value": {"a": [1, 2]}}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "", "value": {"a": {"y": 1}}}])

    def test_test_list_vs_dict_not_equal(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": []}, [{"op": "test", "path": "/a", "value": {}}])

    def test_test_missing_path_is_not_a_test_failure(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertNotIsInstance(ctx.exception, PatchTestFailed)


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, snapshot)

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "test", "path": "/a", "value": 2},
        ])
        self.assertEqual(result, {"a": 2})

    def test_failing_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, [
                {"op": "replace", "path": "/a", "value": 5},
                {"op": "test", "path": "/a", "value": 1},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])


class TestDocumentValidation(unittest.TestCase):
    def test_rejects_invalid_document(self) -> None:
        for bad in ({1: 2}, {1, 2}, float("nan"), (1,)):
            with self.subTest(document=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch(bad, [])

    def test_rejects_invalid_operations_container(self) -> None:
        for bad in (None, {}, "add", 0, False):
            with self.subTest(operations=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, bad)

    def test_scalar_document_root_test(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)


if __name__ == "__main__":
    unittest.main()
