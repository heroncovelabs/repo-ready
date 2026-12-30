import copy
import unittest

from repo_ready.d30a_json_patch_033 import (
    MAX_DEPTH,
    OPERATIONS,
    JsonPatchError,
    JsonPatchTestFailure,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
    validate_json,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_unescape_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ("a/b", "m~n", ""))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_non_str_pointer_rejected(self) -> None:
        for bad in (None, 0, ["/a"], b"/a"):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)


class TestValidateJson(unittest.TestCase):
    def test_accepts_json_values(self) -> None:
        for value in (None, True, 0, -(10**30), 1.5, "s", [], {}, {"a": [1, {"b": None}]}):
            with self.subTest(value=value):
                validate_json(value)

    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json(bad)

    def test_rejects_non_json_types(self) -> None:
        for bad in ((1, 2), {1, 2}, object(), b"x"):
            with self.subTest(value=bad):
                with self.assertRaises(JsonPatchError):
                    validate_json(bad)

    def test_rejects_non_str_keys(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json({1: "a"})

    def test_rejects_cycles_and_excessive_depth(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(JsonPatchError):
            validate_json(cyclic)
        deep: object = []
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(JsonPatchError):
            validate_json(deep)


class TestParsePatch(unittest.TestCase):
    def test_parses_mappings_and_operations(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                PatchOperation("test", "/b", None),
            ]
        )
        self.assertEqual(
            [o.op for o in ops], ["add", "remove", "test"]
        )
        self.assertFalse(ops[1].has_value())
        self.assertTrue(ops[0].has_value())

    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_rejects_non_sequence_patch(self) -> None:
        for bad in (None, "add", {"op": "remove", "path": "/a"}, 3, b""):
            with self.subTest(patch=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch(bad)

    def test_rejects_unsupported_op(self) -> None:
        for bad in ("move", "copy", "ADD", None, 1, ["add"]):
            with self.subTest(op=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": bad, "path": "", "value": 1}])

    def test_rejects_missing_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove"}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"path": "/a"}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a"}])

    def test_rejects_unknown_members(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_rejects_non_str_member_names_without_type_error(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: "x"}])

    def test_rejects_value_on_remove(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])

    def test_rejects_missing_value_on_value_ops(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": op, "path": "/a"}])

    def test_rejects_non_json_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": float("nan")}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": (1, 2)}])

    def test_rejects_bad_entry_type(self) -> None:
        for bad in ("add", None, ["add", "/a"], 7):
            with self.subTest(entry=bad):
                with self.assertRaises(JsonPatchError):
                    parse_patch([bad])

    def test_rejects_bad_path_in_operation(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": "a"}])
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "remove", "path": 3}])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            parse_patch(
                [
                    {"op": "remove", "path": "/a"},
                    {"op": "remove", "path": "/b"},
                    {"op": "nope", "path": "/c"},
                ]
            )


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_array_inserts_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_array_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
            [1],
        )

    def test_add_into_scalar_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 2}])

    def test_add_value_is_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        value["k"].append(2)
        self.assertEqual(result, {"a": {"k": [1]}})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]),
            [2, 3],
        )

    def test_remove_missing_key_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]),
            [1, 5],
        )

    def test_replace_missing_key_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]),
            None,
        )


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]),
            {"a": [1, 2]},
        )

    def test_failing_test_raises_test_failure(self) -> None:
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])

    def test_bool_is_not_equal_to_int(self) -> None:
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_equals_float_by_value(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
            {"a": 1},
        )

    def test_null_and_empty_containers_compare_strictly(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch({"a": []}, [{"op": "test", "path": "/a", "value": {}}])
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch({"a": ""}, [{"op": "test", "path": "/a", "value": None}])

    def test_dict_equality_ignores_key_order(self) -> None:
        apply_patch(
            {"a": {"x": 1, "y": 2}},
            [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}],
        )

    def test_root_test(self) -> None:
        apply_patch([1], [{"op": "test", "path": "", "value": [1]}])
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])


class TestPointerTraversal(unittest.TestCase):
    def test_escaped_keys_address_members(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a~1b/m~0n", "value": 2}]),
            {"a/b": {"m~n": 2}},
        )

    def test_nested_array_path(self) -> None:
        doc = {"items": [{"id": 1}, {"id": 2}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/items/1/id", "value": 3}]),
            {"items": [{"id": 1}, {"id": 3}]},
        )

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/01"}])

    def test_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "remove", "path": "/x"}])

    def test_huge_index_rejected_without_overflow(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/" + "9" * 5000}])

    def test_dash_is_not_traversable(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([[1]], [{"op": "add", "path": "/-/0", "value": 2}])

    def test_descend_through_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])


class TestAtomicity(unittest.TestCase):
    def test_failure_mid_patch_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchTestFailure):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, 2]})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": 2})

    def test_error_names_failing_operation(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(
                {},
                [
                    {"op": "add", "path": "/a", "value": 1},
                    {"op": "remove", "path": "/zzz"},
                ],
            )

    def test_invalid_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("inf")}, [])

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestPublicSurface(unittest.TestCase):
    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(JsonPatchTestFailure, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_deterministic_repeated_results(self) -> None:
        patch = [
            {"op": "add", "path": "/k", "value": {"z": 1, "a": 2}},
            {"op": "replace", "path": "/k/a", "value": 3},
        ]
        first = apply_patch({}, patch)
        for _ in range(3):
            self.assertEqual(apply_patch({}, patch), first)


if __name__ == "__main__":
    unittest.main()
