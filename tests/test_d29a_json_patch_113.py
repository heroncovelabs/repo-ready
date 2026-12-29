import copy
import unittest

from repo_ready.d29a_json_patch_113 import (
    MAX_DEPTH,
    MISSING,
    OPERATIONS,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_pointer,
)


def _doc():
    return {
        "foo": ["bar", "baz"],
        "": 0,
        "a/b": 1,
        "c%d": 2,
        "e^f": 3,
        "g|h": 4,
        "i\\j": 5,
        'k"l': 6,
        " ": 7,
        "m~n": 8,
    }


class TestPointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_valid(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//x"), ("", "x"))

    def test_rejects_bad_pointers(self) -> None:
        for path in ("foo", "/a~", "/a~2", "~0", " /x"):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(path)

    def test_rejects_non_str_pointer(self) -> None:
        for path in (None, 0, ["/a"], b"/a", ("/a",)):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    parse_pointer(path)


class TestJsonEqual(unittest.TestCase):
    def test_numbers_compare_by_value(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertFalse(json_equal(1, 2))

    def test_bool_is_not_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(False, 0))
        self.assertTrue(json_equal(True, True))

    def test_null_and_empty_values_are_distinct(self) -> None:
        for left, right in ((None, 0), (None, ""), ([], {}), ("", 0), (False, None)):
            with self.subTest(left=left, right=right):
                self.assertFalse(json_equal(left, right))

    def test_objects_ignore_order_arrays_do_not(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": [1]}, {"b": [1], "a": 1.0}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_huge_int_compares_without_overflow(self) -> None:
        big = 10**400
        self.assertTrue(json_equal(big, big))
        self.assertFalse(json_equal(big, 10**399))

    def test_rejects_non_json_arguments(self) -> None:
        for left in ((1, 2), {1}, object(), float("nan")):
            with self.subTest(left=left):
                with self.assertRaises(InvalidPatchError):
                    json_equal(left, 1)


class TestPatchOperationValidation(unittest.TestCase):
    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", value=1)

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation(op, "/a")

    def test_none_is_a_valid_value(self) -> None:
        operation = PatchOperation("replace", "/a", value=None)
        self.assertIsNone(operation.value)
        self.assertEqual(apply_patch({"a": 1}, [operation]), {"a": None})

    def test_unsupported_ops_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation(op, "/a", value=1)

    def test_value_is_copied_on_construction(self) -> None:
        payload = {"x": [1]}
        operation = PatchOperation("add", "/a", value=payload)
        payload["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})

    def test_rejects_non_json_values(self) -> None:
        bad_values = (
            (1, 2),
            {1, 2},
            {"a": (1,)},
            float("inf"),
            float("nan"),
            b"x",
            object(),
        )
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation("add", "/a", value=value)

    def test_rejects_non_str_object_keys(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", value={1: "x"})

    def test_rejects_cyclic_value(self) -> None:
        cycle = []
        cycle.append(cycle)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", value=cycle)

    def test_rejects_too_deep_value(self) -> None:
        deep = None
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", value=deep)

    def test_missing_sentinel_is_not_none(self) -> None:
        self.assertIsNot(MISSING, None)
        self.assertEqual(repr(MISSING), "MISSING")


class TestFromMapping(unittest.TestCase):
    def test_valid_records(self) -> None:
        self.assertEqual(
            PatchOperation.from_mapping({"op": "add", "path": "/a", "value": 1}),
            PatchOperation("add", "/a", 1),
        )
        self.assertEqual(
            PatchOperation.from_mapping({"op": "remove", "path": "/a"}),
            PatchOperation("remove", "/a"),
        )

    def test_rejects_non_dict_records(self) -> None:
        for record in (["op"], ("op", "add"), "add", None, 3):
            with self.subTest(record=record):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation.from_mapping(record)

    def test_rejects_non_str_keys(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "remove", "path": "/a", 1: 2})

    def test_rejects_missing_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"path": "/a", "value": 1})
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "add", "value": 1})
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "add", "path": "/a"})

    def test_rejects_unexpected_members(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "remove", "path": "/a", "value": 1})
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping(
                {"op": "add", "path": "/a", "value": 1, "from": "/b"}
            )

    def test_rejects_non_str_op(self) -> None:
        for op in (1, None, ["add"], {"x": 1}):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    PatchOperation.from_mapping({"op": op, "path": "/a", "value": 1})

    def test_rejects_unsupported_op(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "move", "path": "/a", "from": "/b"})

    def test_rejects_non_str_path(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation.from_mapping({"op": "remove", "path": 0})


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(result, {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}])
        self.assertEqual(result, {"a": 9})

    def test_add_array_element_at_index(self) -> None:
        result = apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}])
        self.assertEqual(result, {"a": [1, 2, 3]})

    def test_add_array_end_with_dash(self) -> None:
        result = apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})

    def test_add_array_index_equal_to_length(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_past_array_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1]
        )

    def test_add_to_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_rejects_leading_zero_index(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/01", "value": 2}])

    def test_add_rejects_non_numeric_index(self) -> None:
        for token in ("x", "-1", "+1", "1.0", " 1"):
            with self.subTest(token=token):
                with self.assertRaises(PatchApplicationError):
                    apply_patch([1], [{"op": "add", "path": "/" + token, "value": 2}])

    def test_huge_index_is_rejected_cleanly(self) -> None:
        path = "/" + "9" * 5000
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": path, "value": 2}])


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )

    def test_remove_array_element(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]),
            {"a": [1, 3]},
        )

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_null_member_keeps_nothing_else(self) -> None:
        self.assertEqual(
            apply_patch({"a": None, "b": 1}, [{"op": "remove", "path": "/a"}]),
            {"b": 1},
        )


class TestApplyReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]),
            {"a": "x"},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]),
            [9, 2],
        )

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_replace_dash_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 2}])

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]),
            None,
        )


class TestApplyTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]),
            {"a": [1, 2]},
        )

    def test_failing_test_fails(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_test_uses_strict_types(self) -> None:
        for value in (True, "1", None, [], {}):
            with self.subTest(value=value):
                with self.assertRaises(PatchApplicationError):
                    apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": value}])

    def test_test_numeric_equality(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}])


class TestApplyPatchGeneral(unittest.TestCase):
    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_empty_tuple_patch(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, ()), {"a": 1})

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
            {"op": "test", "path": "/x", "value": 2},
            {"op": "add", "path": "/y", "value": 3},
            {"op": "remove", "path": "/x"},
        ]
        self.assertEqual(apply_patch({}, patch), {"y": 3})

    def test_accepts_patch_operation_instances(self) -> None:
        patch = [PatchOperation("add", "/b", value=[1]), PatchOperation("remove", "/a")]
        self.assertEqual(apply_patch({"a": 0}, patch), {"b": [1]})

    def test_mixes_instances_and_mappings(self) -> None:
        patch = [PatchOperation("add", "/b", value=1), {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch({}, patch), {})

    def test_input_document_is_not_mutated(self) -> None:
        document = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(document)
        apply_patch(document, [{"op": "add", "path": "/a/1/c", "value": 3}])
        self.assertEqual(document, snapshot)

    def test_failure_rolls_back_all_changes(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(document, snapshot)

    def test_failure_reports_operation_index(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1},
                             {"op": "remove", "path": "/zzz"}])
        self.assertEqual(ctx.exception.index, 1)

    def test_result_does_not_alias_value(self) -> None:
        payload = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": payload}])
        result["a"]["x"].append(2)
        self.assertEqual(payload, {"x": [1]})

    def test_escaped_keys_address_members(self) -> None:
        document = {"a/b": 1, "m~n": 2, "": 3}
        result = apply_patch(
            document,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "replace", "path": "/m~0n", "value": 20},
                {"op": "replace", "path": "/", "value": 30},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "m~n": 20, "": 30})

    def test_nested_array_and_object_paths(self) -> None:
        document = {"a": [{"b": [1, 2]}]}
        result = apply_patch(
            document, [{"op": "replace", "path": "/a/0/b/1", "value": 5}]
        )
        self.assertEqual(result, {"a": [{"b": [1, 5]}]})

    def test_remove_then_readd_same_key(self) -> None:
        result = apply_patch(
            {"a": 1},
            [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/a", "value": 2}],
        )
        self.assertEqual(result, {"a": 2})

    def test_scalar_root_document(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)
        self.assertEqual(
            apply_patch(5, [{"op": "replace", "path": "", "value": "x"}]), "x"
        )

    def test_large_integers_are_preserved(self) -> None:
        big = 10**300
        self.assertEqual(
            apply_patch({"a": 0}, [{"op": "replace", "path": "/a", "value": big}]),
            {"a": big},
        )

    def test_bool_document_values_are_not_numbers(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])


class TestApplyPatchInvalidInput(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in (None, {}, "add", {"op": "remove", "path": "/a"}, 0):
            with self.subTest(patch=patch):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({"a": 1}, patch)

    def test_patch_items_must_be_valid_records(self) -> None:
        for item in (None, "remove", ["op"], {"op": "remove"}, {"op": "x", "path": ""}):
            with self.subTest(item=item):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({"a": 1}, [item])

    def test_invalid_record_reports_position(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            apply_patch({}, [{"op": "remove", "path": "/a"}, None])
        self.assertIn("patch[1]", str(ctx.exception))

    def test_invalid_record_rejected_before_any_op_runs(self) -> None:
        document = {"a": 1}
        with self.assertRaises(InvalidPatchError):
            apply_patch(
                document,
                [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}],
            )
        self.assertEqual(document, {"a": 1})

    def test_document_must_be_json(self) -> None:
        for document in ({1, 2}, (1, 2), {"a": object()}, float("nan"), {1: 2}):
            with self.subTest(document=document):
                with self.assertRaises(InvalidPatchError):
                    apply_patch(document, [])

    def test_cyclic_document_rejected(self) -> None:
        cycle = []
        cycle.append(cycle)
        with self.assertRaises(InvalidPatchError):
            apply_patch(cycle, [])

    def test_all_errors_are_json_patch_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "bad")
        self.assertTrue(issubclass(JsonPatchError, ValueError))


class TestErrorsAreTyped(unittest.TestCase):
    def test_non_json_document_is_invalid_not_type_error(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": set()}, [])

    def test_non_str_key_inside_nested_document_is_invalid(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": [[1]], "b": {2: 3}}, [])


if __name__ == "__main__":
    unittest.main()
