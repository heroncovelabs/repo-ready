import copy
import math
import unittest

from repo_ready.d29a_json_patch_073 import (
    MAX_DEPTH,
    NO_VALUE,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_operation,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for path in ("/a~", "/a~2", "/~"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(path)

    def test_non_string_path_rejected(self) -> None:
        for path in (None, 1, ["/a"], b"/a"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(path)


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_array_inserts_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_array_index_equal_to_length(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_index_past_end_rejected(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])
        self.assertEqual(ctx.exception.index, 0)

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
            [1],
        )

    def test_add_nested_under_missing_parent_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_null_value_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/k", "value": None}]),
            {"k": None},
        )

    def test_added_value_is_copied(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3]
        )

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])

    def test_remove_out_of_range_index_rejected(self) -> None:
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
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]),
            {"a": 5},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 7}]),
            [1, 7],
        )

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_equal_to_length_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x"
        )


class TestTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1, 2]}]),
            {"a": [1, 2]},
        )

    def test_failing_test_rejected_with_index(self) -> None:
        ops = [
            {"op": "add", "path": "/b", "value": 1},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({"a": 1}, ops)
        self.assertEqual(ctx.exception.index, 1)

    def test_test_missing_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])

    def test_test_uses_json_equality(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
            {"a": 1},
        )


class TestJsonEqual(unittest.TestCase):
    def test_equal_values(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))

    def test_unequal_values(self) -> None:
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 1}))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal(None, False))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(True, 1))


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(document)
        ops = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 4},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(document, ops)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(document, snapshot)

    def test_success_does_not_alias_input(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(document, {"a": [1]})

    def test_operations_apply_in_order(self) -> None:
        ops = [
            {"op": "add", "path": "/x", "value": 1},
            {"op": "replace", "path": "/x", "value": 2},
            {"op": "test", "path": "/x", "value": 2},
            {"op": "remove", "path": "/x"},
        ]
        self.assertEqual(apply_patch({}, ops), {})

    def test_empty_patch_returns_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)

    def test_patch_may_be_tuple(self) -> None:
        self.assertEqual(
            apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1}
        )


class TestPatchOperation(unittest.TestCase):
    def test_parse_operation_from_dict(self) -> None:
        self.assertEqual(
            parse_operation({"op": "add", "path": "/a", "value": 1}),
            PatchOperation(op="add", path="/a", value=1),
        )

    def test_remove_has_no_value(self) -> None:
        op = parse_operation({"op": "remove", "path": "/a"})
        self.assertIs(op.value, NO_VALUE)

    def test_parse_operation_passes_through_instances(self) -> None:
        op = PatchOperation(op="remove", path="/a")
        self.assertIs(parse_operation(op), op)

    def test_instances_can_be_applied(self) -> None:
        op = PatchOperation(op="add", path="/a", value=[1])
        self.assertEqual(apply_patch({}, [op]), {"a": [1]})

    def test_null_value_is_distinct_from_no_value(self) -> None:
        op = parse_operation({"op": "replace", "path": "/a", "value": None})
        self.assertIsNone(op.value)

    def test_dataclass_validates_directly(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op=["add"], path="/a", value=1)


class TestMalformedRecords(unittest.TestCase):
    def assertRejected(self, record: object) -> None:
        with self.subTest(record=record):
            with self.assertRaises(JsonPatchError):
                parse_operation(record)

    def test_non_dict_records(self) -> None:
        for record in (None, [], ("op",), "add", 1, True):
            self.assertRejected(record)

    def test_missing_members(self) -> None:
        self.assertRejected({"op": "add", "value": 1})
        self.assertRejected({"path": "/a", "value": 1})
        self.assertRejected({"op": "add", "path": "/a"})

    def test_unknown_op(self) -> None:
        self.assertRejected({"op": "move", "path": "/a", "from": "/b"})
        self.assertRejected({"op": "ADD", "path": "/a", "value": 1})

    def test_non_string_op(self) -> None:
        self.assertRejected({"op": ["add"], "path": "/a", "value": 1})
        self.assertRejected({"op": None, "path": "/a", "value": 1})

    def test_non_string_path(self) -> None:
        self.assertRejected({"op": "add", "path": 1, "value": 1})
        self.assertRejected({"op": "remove", "path": ["a"]})

    def test_extra_members_rejected(self) -> None:
        self.assertRejected({"op": "remove", "path": "/a", "value": 1})
        self.assertRejected({"op": "add", "path": "/a", "value": 1, "from": "/b"})

    def test_non_string_member_name_rejected(self) -> None:
        self.assertRejected({"op": "remove", "path": "/a", 1: 2})

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                self.assertRejected({"op": op, "path": "/a"})

    def test_bad_value_rejected(self) -> None:
        self.assertRejected({"op": "add", "path": "/a", "value": float("nan")})
        self.assertRejected({"op": "add", "path": "/a", "value": {1: 2}})
        self.assertRejected({"op": "add", "path": "/a", "value": {1, 2}})
        self.assertRejected({"op": "add", "path": "/a", "value": object()})

    def test_apply_reports_malformed_record_index(self) -> None:
        ops = [{"op": "add", "path": "/a", "value": 1}, {"op": "bogus", "path": "/b"}]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, ops)
        self.assertEqual(ctx.exception.index, 1)


class TestInvalidArguments(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in (None, {"op": "add"}, "abc", 3):
            with self.subTest(patch=patch):
                with self.assertRaises(TypeError):
                    apply_patch({}, patch)

    def test_document_must_be_json(self) -> None:
        for document in ({1, 2}, object(), {1: "a"}, float("inf"), [math.nan]):
            with self.subTest(document=document):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [])

    def test_huge_integers_are_fine(self) -> None:
        big = 10 ** 400
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/n", "value": big}]), {"n": big}
        )
        self.assertTrue(json_equal(big, big))
        self.assertFalse(json_equal(big, 1))

    def test_validate_json_value_accepts_plain_json(self) -> None:
        validate_json_value({"a": [None, True, 1, 1.5, "s", {}]})

    def test_validate_json_value_rejects_non_finite(self) -> None:
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    validate_json_value(value)

    def test_validate_json_value_rejects_non_str_keys(self) -> None:
        with self.assertRaises(JsonPatchError):
            validate_json_value({None: 1})

    def test_excessive_depth_rejected(self) -> None:
        nested: list = []
        for _ in range(MAX_DEPTH + 5):
            nested = [nested]
        with self.assertRaises(JsonPatchError):
            validate_json_value(nested)
        with self.assertRaises(JsonPatchError):
            apply_patch(nested, [])

    def test_document_with_non_json_leaf_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1, 2)}, [])


class TestPointerEdgeCases(unittest.TestCase):
    def test_escaped_keys_address_members(self) -> None:
        document = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            document,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "replace", "path": "/m~0n", "value": 20},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_non_numeric_index_rejected(self) -> None:
        for token in ("x", "-1", "1.0", " 1"):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1], [{"op": "test", "path": "/" + token, "value": 1}])

    def test_dash_is_not_traversable(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([[1]], [{"op": "add", "path": "/-/0", "value": 2}])

    def test_traversing_through_scalar_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])

    def test_huge_index_is_out_of_range(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/" + "9" * 40}])


if __name__ == "__main__":
    unittest.main()
