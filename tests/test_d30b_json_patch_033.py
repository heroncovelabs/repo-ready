import copy
import math
import unittest

from repo_ready.d30b_json_patch_033 import (
    MAX_DEPTH,
    NO_VALUE,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))

    def test_tilde_one_then_tilde_zero_order(self) -> None:
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for bad in ("/a~2", "/a~", "/~"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=bad):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(bad)


class TestAddOperation(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]),
            {"a": 9},
        )

    def test_add_inserts_into_array_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_at_length_index_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_dash_appends(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )

    def test_add_to_empty_array_at_zero(self) -> None:
        self.assertEqual(
            apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"]
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1]
        )

    def test_add_past_array_end_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 0}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_add_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
        result["k"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3]
        )

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])


class TestReplaceOperation(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]),
            {"a": 2},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]),
            [1, 5],
        )

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]),
            None,
        )

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_at_length_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


class TestTestOperation(unittest.TestCase):
    def test_passing_test_leaves_document_unchanged(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]), doc
        )

    def test_failing_test_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "", "value": [2]}])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_int_equals_float(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
            {"a": 1},
        )

    def test_test_array_order_matters(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [2, 1]}])


class TestAtomicRollback(unittest.TestCase):
    def test_failure_midway_keeps_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 999},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_returns_no_partial_result(self) -> None:
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, patch)

    def test_operations_apply_in_order(self) -> None:
        self.assertEqual(
            apply_patch(
                {"a": []},
                [
                    {"op": "add", "path": "/a/-", "value": 1},
                    {"op": "add", "path": "/a/-", "value": 2},
                    {"op": "replace", "path": "/a/0", "value": 0},
                ],
            ),
            {"a": [0, 2]},
        )

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])


class TestPatchValidation(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for bad in ({"op": "add"}, "add", None, 1, b"", {"op": "test", "path": "", "value": 1}):
            with self.subTest(patch=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, bad)

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(
            apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1}
        )

    def test_record_must_be_object(self) -> None:
        for bad in (["add", "/a"], "add", None, 3):
            with self.subTest(record=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [bad])

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, 1, ["add"]):
            with self.subTest(op=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": bad, "path": "", "value": 1}])

    def test_missing_op_or_path_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "value": 1}])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1, 1: 2}])

    def test_path_must_be_string(self) -> None:
        for bad in (None, 0, ["/a"], ("/a",)):
            with self.subTest(path=bad):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": "add", "path": bad, "value": 1}])

    def test_malformed_pointer_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~3"}])

    def test_add_and_replace_and_test_require_value(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [{"op": op, "path": "/a"}])

    def test_remove_must_not_carry_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": None}])

    def test_value_none_is_a_real_value(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None}
        )

    def test_value_must_be_json(self) -> None:
        bad_values = (
            (1 + 2j),
            b"bytes",
            (1, 2),
            {1, 2},
            object(),
            math.nan,
            math.inf,
            -math.inf,
            {1: "int key"},
        )
        for bad in bad_values:
            with self.subTest(value=repr(bad)):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [{"op": "add", "path": "/a", "value": bad}])

    def test_huge_int_value_is_accepted_without_overflow(self) -> None:
        big = 10 ** 400
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": big}]), {"a": big}
        )

    def test_nested_non_json_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": [1, {"x": {1}}]}])

    def test_cyclic_value_rejected(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": cyc}])

    def test_cyclic_document_rejected(self) -> None:
        doc: dict = {}
        doc["self"] = doc
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [])

    def test_shared_but_acyclic_value_accepted(self) -> None:
        shared = [1]
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a", "value": [shared, shared]}]),
            {"a": [[1], [1]]},
        )

    def test_deep_nesting_rejected(self) -> None:
        deep: list = []
        node = deep
        for _ in range(MAX_DEPTH + 5):
            nxt: list = []
            node.append(nxt)
            node = nxt
        with self.assertRaises(JsonPatchError):
            apply_patch(deep, [])

    def test_document_must_be_json(self) -> None:
        for bad in ((1, 2), {1}, object(), math.nan, {1: 2}):
            with self.subTest(document=repr(bad)):
                with self.assertRaises(JsonPatchError):
                    apply_patch(bad, [])

    def test_document_scalar_roots_allowed(self) -> None:
        for doc in (None, True, 0, 1.5, "s", "", False, []):
            with self.subTest(document=repr(doc)):
                self.assertEqual(apply_patch(doc, []), doc)


class TestArrayIndexValidation(unittest.TestCase):
    def test_invalid_index_tokens_rejected(self) -> None:
        for token in ("-1", "+1", "01", "1.0", " 1", "1 ", "a", "", "1\n", "0x1"):
            with self.subTest(token=token):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "remove", "path": "/" + token}])

    def test_index_newline_suffix_rejected_for_add(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/0\n", "value": 0}])

    def test_zero_index_accepted(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "remove", "path": "/0"}]), [])

    def test_dash_in_middle_of_path_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [[1]]}, [{"op": "add", "path": "/a/-/0", "value": 0}])

    def test_index_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_descend_past_scalar_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(5, [{"op": "test", "path": "/a", "value": 0}])

    def test_intermediate_index_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": []}, [{"op": "add", "path": "/a/0/x", "value": 0}])


class TestJsonEqual(unittest.TestCase):
    def test_bool_never_equals_number(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(False, 0))
        self.assertFalse(json_equal(1, True))

    def test_number_equality_across_int_float(self) -> None:
        self.assertTrue(json_equal(2, 2.0))
        self.assertFalse(json_equal(2, 2.5))

    def test_none_and_string_and_type_mismatch(self) -> None:
        self.assertTrue(json_equal(None, None))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal({}, None))

    def test_objects_ignore_key_order(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_nested_structures(self) -> None:
        self.assertTrue(json_equal([{"a": [1, None]}], [{"a": [1.0, None]}]))
        self.assertFalse(json_equal([{"a": [1, None]}], [{"a": [None, 1]}]))


class TestParsePatch(unittest.TestCase):
    def test_parses_to_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="add", path="/a", value=1),
                PatchOperation(op="remove", path="/b"),
            ),
        )

    def test_remove_operation_has_no_value_sentinel(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/b"}])
        self.assertIs(op.value, NO_VALUE)

    def test_error_names_operation_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "test", "path": "", "value": 1}, {"op": "bogus", "path": ""}])
        self.assertIn("operation 1", str(ctx.exception))


class TestPatchOperationDataclass(unittest.TestCase):
    def test_valid_operations_construct(self) -> None:
        PatchOperation(op="add", path="/a", value=None)
        PatchOperation(op="remove", path="")

    def test_accepts_operation_objects_in_patch(self) -> None:
        self.assertEqual(
            apply_patch({}, [PatchOperation(op="add", path="/a", value=[1])]),
            {"a": [1]},
        )

    def test_rejects_unknown_op(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a", value=1)

    def test_rejects_non_string_op_and_path(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op=None, path="/a", value=1)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path=None, value=1)  # type: ignore[arg-type]

    def test_rejects_value_on_remove_and_missing_value_otherwise(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="/a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a")

    def test_rejects_non_json_value(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=object())

    def test_rejects_bad_pointer(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="remove", path="a")

    def test_is_frozen(self) -> None:
        op = PatchOperation(op="add", path="/a", value=1)
        with self.assertRaises(AttributeError):
            op.path = "/b"  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"z": [1, 2], "a": {"k": "v"}}
        patch = [
            {"op": "add", "path": "/a/n", "value": 0},
            {"op": "remove", "path": "/z/0"},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))
        self.assertEqual(list(first["a"]), ["k", "n"])


if __name__ == "__main__":
    unittest.main()
