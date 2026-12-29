import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_json_patch_093 import (
    ADD,
    MAX_DEPTH,
    REMOVE,
    REPLACE,
    TEST,
    InvalidPatchError,
    JsonPatchError,
    PatchOperation,
    PatchPathError,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_operations,
    validate_json_value,
)


class TestHappyPaths(unittest.TestCase):
    def test_empty_operations_return_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": ADD, "path": "/a", "value": 1}]), {"a": 1})

    def test_add_replaces_existing_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": ADD, "path": "/a", "value": 2}])
        self.assertEqual(result, {"a": 2})

    def test_add_array_insert_middle(self) -> None:
        result = apply_patch([1, 3], [{"op": ADD, "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2, 3])

    def test_add_array_dash_appends(self) -> None:
        result = apply_patch([1], [{"op": ADD, "path": "/-", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_add_array_at_length_index(self) -> None:
        result = apply_patch([1], [{"op": ADD, "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": REMOVE, "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": REMOVE, "path": "/0"}]), [2, 3])

    def test_replace_member_and_element(self) -> None:
        result = apply_patch({"a": [1, 2]}, [{"op": REPLACE, "path": "/a/1", "value": 9}])
        self.assertEqual(result, {"a": [1, 9]})
        result = apply_patch({"a": 1}, [{"op": REPLACE, "path": "/a", "value": None}])
        self.assertEqual(result, {"a": None})

    def test_test_success_keeps_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": TEST, "path": "/a", "value": 1}]), {"a": 1})

    def test_root_add_and_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": REPLACE, "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": ADD, "path": "", "value": "x"}]), "x")

    def test_root_test(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": TEST, "path": "", "value": [1]}]), [1])
        with self.assertRaises(PatchTestFailed):
            apply_patch([1], [{"op": TEST, "path": "", "value": [2]}])

    def test_sequential_operations_apply_in_order(self) -> None:
        ops = [
            {"op": ADD, "path": "/list", "value": []},
            {"op": ADD, "path": "/list/-", "value": "x"},
            {"op": REPLACE, "path": "/list/0", "value": "y"},
            {"op": TEST, "path": "/list/0", "value": "y"},
            {"op": REMOVE, "path": "/list/0"},
        ]
        self.assertEqual(apply_patch({}, ops), {"list": []})

    def test_pointer_escapes(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [
            {"op": REPLACE, "path": "/a~1b", "value": 10},
            {"op": REPLACE, "path": "/m~0n", "value": 20},
        ])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_key_order_is_preserved(self) -> None:
        result = apply_patch({"b": 1, "a": 2}, [{"op": ADD, "path": "/c", "value": 3}])
        self.assertEqual(list(result), ["b", "a", "c"])

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [
            {"op": ADD, "path": "/a", "value": value},
            {"op": ADD, "path": "/a/x/-", "value": 2},
        ])
        self.assertEqual(result, {"a": {"x": [1, 2]}})
        self.assertEqual(value, {"x": [1]})

    def test_index_with_leading_zero_rejected_not_confused(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch([1, 2], [{"op": REMOVE, "path": "/01"}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = {"a": [1, 2], "b": {"c": 1}}
        with self.assertRaises(PatchPathError):
            apply_patch(doc, [
                {"op": ADD, "path": "/a/-", "value": 3},
                {"op": REMOVE, "path": "/b/c"},
                {"op": REMOVE, "path": "/missing"},
            ])
        self.assertEqual(doc, snapshot)

    def test_failed_test_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(PatchTestFailed):
            apply_patch(doc, [
                {"op": REPLACE, "path": "/a", "value": 2},
                {"op": TEST, "path": "/a", "value": 3},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_failure_does_not_mutate_operation_values(self) -> None:
        op = PatchOperation(ADD, "/a/-", [1])
        with self.assertRaises(PatchPathError):
            apply_patch({}, [op, PatchOperation(REMOVE, "/zz")])
        self.assertEqual(op.value, [1])


class TestTestSemantics(unittest.TestCase):
    def test_bool_is_not_equal_to_number(self) -> None:
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": 1}, [{"op": TEST, "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": False}, [{"op": TEST, "path": "/a", "value": 0}])

    def test_int_and_float_compare_numerically(self) -> None:
        apply_patch({"a": 1}, [{"op": TEST, "path": "/a", "value": 1.0}])

    def test_null_and_nested_equality(self) -> None:
        apply_patch({"a": None}, [{"op": TEST, "path": "/a", "value": None}])
        apply_patch({"a": {"x": [1, {"y": "z"}]}},
                    [{"op": TEST, "path": "/a", "value": {"x": [1, {"y": "z"}]}}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": {"x": 1}}, [{"op": TEST, "path": "/a", "value": {"x": 1, "y": 2}}])

    def test_json_equal_direct(self) -> None:
        self.assertTrue(json_equal([1, "a"], [1.0, "a"]))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal({"a": 1}, [1]))
        self.assertFalse(json_equal(False, None))

    def test_test_on_missing_member_is_path_error(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch({}, [{"op": TEST, "path": "/a", "value": 1}])


class TestPathErrors(unittest.TestCase):
    def test_remove_missing_member(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch({}, [{"op": REMOVE, "path": "/a"}])

    def test_replace_missing_member(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch({}, [{"op": REPLACE, "path": "/a", "value": 1}])

    def test_missing_intermediate_member(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch({}, [{"op": ADD, "path": "/a/b", "value": 1}])

    def test_descend_into_scalar(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch({"a": 1}, [{"op": ADD, "path": "/a/b", "value": 1}])

    def test_array_index_out_of_range(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch([1], [{"op": REMOVE, "path": "/1"}])
        with self.assertRaises(PatchPathError):
            apply_patch([1], [{"op": ADD, "path": "/2", "value": 0}])
        with self.assertRaises(PatchPathError):
            apply_patch([], [{"op": REPLACE, "path": "/0", "value": 0}])

    def test_huge_index_is_range_error_not_overflow(self) -> None:
        huge = "9" * 5000
        with self.assertRaises(PatchPathError):
            apply_patch([1], [{"op": REMOVE, "path": "/" + huge}])

    def test_invalid_index_tokens(self) -> None:
        for token in ("-", "+1", "1.0", " 1", "-1", "x"):
            with self.subTest(token=token):
                with self.assertRaises(PatchPathError):
                    apply_patch([1], [{"op": REMOVE, "path": "/" + token}])

    def test_dash_is_not_valid_for_replace_or_remove(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch([1], [{"op": REMOVE, "path": "/-"}])
        with self.assertRaises(PatchPathError):
            apply_patch([1], [{"op": REPLACE, "path": "/-", "value": 0}])

    def test_remove_whole_document_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": 1}, [{"op": REMOVE, "path": ""}])

    def test_add_under_scalar_root(self) -> None:
        with self.assertRaises(PatchPathError):
            apply_patch(5, [{"op": ADD, "path": "/a", "value": 1}])


class TestInvalidInput(unittest.TestCase):
    def test_operations_must_be_sequence(self) -> None:
        for ops in ("abc", b"x", {"op": ADD}, None, 5):
            with self.subTest(ops=ops):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, ops)

    def test_record_must_be_mapping(self) -> None:
        for record in (["add", "/a"], "add", None, 1):
            with self.subTest(record=record):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [record])

    def test_unsupported_op(self) -> None:
        for op in ("move", "copy", "ADD", "", None, 1, ["add"], {"add": 1}):
            with self.subTest(op=op):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": op, "path": "", "value": 1}])

    def test_missing_or_extra_record_keys(self) -> None:
        bad = [
            {"op": ADD, "path": "/a"},
            {"op": REPLACE, "path": "/a"},
            {"op": TEST, "path": "/a"},
            {"op": REMOVE, "path": "/a", "value": 1},
            {"op": REMOVE},
            {"path": "/a", "value": 1},
            {"op": ADD, "path": "/a", "value": 1, "from": "/b"},
            {"op": ADD, "path": "/a", "value": 1, "extra": None},
        ]
        for record in bad:
            with self.subTest(record=record):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [record])

    def test_non_str_record_key(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_operations([{"op": ADD, "path": "/a", "value": 1, 1: 2}])

    def test_path_must_be_str(self) -> None:
        for path in (None, 0, ["/a"], b"/a"):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": ADD, "path": path, "value": 1}])

    def test_path_must_start_with_slash(self) -> None:
        for path in ("a", "a/b", " /a", "#/a"):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": ADD, "path": path, "value": 1}])

    def test_bad_tilde_escapes(self) -> None:
        for path in ("/~", "/~2", "/a~", "/~~"):
            with self.subTest(path=path):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": ADD, "path": path, "value": 1}])

    def test_invalid_values_rejected(self) -> None:
        bad_values = [
            float("nan"),
            float("inf"),
            -float("inf"),
            {1: "x"},
            {("a",): 1},
            {1, 2},
            (1, 2),
            object(),
            b"raw",
        ]
        for value in bad_values:
            with self.subTest(value=repr(value)[:40]):
                with self.assertRaises(InvalidPatchError):
                    apply_patch({}, [{"op": ADD, "path": "/a", "value": value}])

    def test_cyclic_value_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": ADD, "path": "/a", "value": cyclic}])
        cyc_dict: dict = {}
        cyc_dict["self"] = cyc_dict
        with self.assertRaises(InvalidPatchError):
            validate_json_value(cyc_dict)

    def test_document_validated(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": {1}}, [])
        with self.assertRaises(InvalidPatchError):
            apply_patch(float("nan"), [])

    def test_unhashable_op_does_not_raise_type_error(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": [ADD], "path": "", "value": 1}])

    def test_depth_limit(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(InvalidPatchError):
            validate_json_value(value)
        validate_json_value([1, [2, {"a": [3]}]])

    def test_huge_int_value_is_accepted(self) -> None:
        big = 10 ** 400
        self.assertEqual(apply_patch({}, [{"op": ADD, "path": "/a", "value": big}]), {"a": big})

    def test_huge_int_in_test_does_not_overflow(self) -> None:
        big = 10 ** 400
        apply_patch({"a": big}, [{"op": TEST, "path": "/a", "value": big}])
        with self.assertRaises(PatchTestFailed):
            apply_patch({"a": big}, [{"op": TEST, "path": "/a", "value": 1.0}])

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(InvalidPatchError, ValueError))
        self.assertTrue(issubclass(PatchPathError, JsonPatchError))
        self.assertTrue(issubclass(PatchTestFailed, JsonPatchError))


class TestPatchOperation(unittest.TestCase):
    def test_constructs_valid_operations(self) -> None:
        self.assertEqual(PatchOperation(ADD, "/a", 1).value, 1)
        self.assertEqual(PatchOperation(REMOVE, "/a").op, REMOVE)

    def test_rejects_invalid_construction(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("move", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation(ADD, "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation(REMOVE, "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation(TEST, "a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation(ADD, "/a", float("nan"))
        with self.assertRaises(InvalidPatchError):
            PatchOperation(["add"], "/a", 1)

    def test_is_frozen(self) -> None:
        op = PatchOperation(ADD, "/a", 1)
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_parse_accepts_operation_instances_and_mixed_list(self) -> None:
        op = PatchOperation(ADD, "/a", 1)
        parsed = parse_operations([op, {"op": REMOVE, "path": "/a"}])
        self.assertEqual(parsed, [op, PatchOperation(REMOVE, "/a")])
        self.assertEqual(parse_operations(()), [])

    def test_parse_accepts_tuple_of_records(self) -> None:
        result = apply_patch({}, ({"op": ADD, "path": "/a", "value": 1},))
        self.assertEqual(result, {"a": 1})


if __name__ == "__main__":
    unittest.main()
