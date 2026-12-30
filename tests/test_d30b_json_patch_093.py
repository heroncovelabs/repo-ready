import copy
import unittest

from repo_ready.d30b_json_patch_093 import (
    MISSING,
    SUPPORTED_OPS,
    PatchError,
    PatchOperation,
    apply_patch,
    parse_operation,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ["a", "b"])
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_invalid_escape_rejected(self) -> None:
        for pointer in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(PatchError):
                    parse_pointer(pointer)

    def test_non_string_pointer_is_type_error(self) -> None:
        for pointer in (None, 1, ["/a"], b"/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(TypeError):
                    parse_pointer(pointer)


class TestParseOperation(unittest.TestCase):
    def test_valid_record(self) -> None:
        op = parse_operation({"op": "add", "path": "/a", "value": 1})
        self.assertEqual(op, PatchOperation("add", "/a", 1))

    def test_remove_has_no_value(self) -> None:
        op = parse_operation({"op": "remove", "path": "/a"})
        self.assertIs(op.value, MISSING)

    def test_non_object_record_rejected(self) -> None:
        for record in ([("op", "add")], "add", None, 3):
            with self.subTest(record=record):
                with self.assertRaises(PatchError):
                    parse_operation(record)

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_operation({1: "x", "op": "remove", "path": "/a"})

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_operation({"op": "remove", "path": "/a", "from": "/b"})

    def test_missing_op_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_operation({"path": "/a"})

    def test_missing_path_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_operation({"op": "remove"})

    def test_non_string_op_rejected(self) -> None:
        for op in (None, 1, ["add"], ("add",)):
            with self.subTest(op=op):
                with self.assertRaises(PatchError):
                    parse_operation({"op": op, "path": "/a", "value": 1})

    def test_unsupported_op_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", " add"):
            with self.subTest(op=op):
                with self.assertRaises(PatchError):
                    parse_operation({"op": op, "path": "/a", "value": 1})

    def test_non_string_path_rejected(self) -> None:
        for path in (None, 0, ["/a"]):
            with self.subTest(path=path):
                with self.assertRaises(PatchError):
                    parse_operation({"op": "remove", "path": path})

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op):
                with self.assertRaises(PatchError):
                    parse_operation({"op": op, "path": "/a"})

    def test_value_forbidden_for_remove(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation("remove", "/a", 1)

    def test_null_value_is_a_real_value(self) -> None:
        op = parse_operation({"op": "replace", "path": "/a", "value": None})
        self.assertIsNone(op.value)

    def test_non_json_value_is_type_error(self) -> None:
        for value in ({1, 2}, (1, 2), b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_operation({"op": "add", "path": "/a", "value": value})

    def test_non_finite_float_value_rejected(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_operation({"op": "add", "path": "/a", "value": value})

    def test_non_string_object_key_in_value_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_operation({"op": "add", "path": "/a", "value": {1: "x"}})

    def test_cyclic_value_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            parse_operation({"op": "add", "path": "/a", "value": cyclic})

    def test_huge_int_value_is_accepted_without_overflow(self) -> None:
        big = 10 ** 400
        op = parse_operation({"op": "add", "path": "/a", "value": big})
        self.assertEqual(apply_patch({}, [op]), {"a": big})

    def test_supported_ops_constant(self) -> None:
        self.assertEqual(SUPPORTED_OPS, frozenset({"add", "remove", "replace", "test"}))


class TestApplyAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_element_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_at_front_and_end(self) -> None:
        doc = [2]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 1}]), [1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 3}]), [2, 3])

    def test_add_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_into_empty_array_at_zero(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])

    def test_add_index_past_end_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_nested_requires_existing_parent(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_nested_into_existing_parent(self) -> None:
        self.assertEqual(
            apply_patch({"a": {}}, [{"op": "add", "path": "/a/b", "value": 1}]), {"a": {"b": 1}}
        )

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]), {"a/b~c": 1}
        )


class TestApplyRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 5}]), [5, 2])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_dash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


class TestApplyTest(unittest.TestCase):
    def test_test_passes_and_document_unchanged(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_mismatch_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_target_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_bool_is_not_int(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])

    def test_test_numeric_equality_int_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_null_is_not_missing(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": None}, [{"op": "test", "path": "/b", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_test_dict_key_order_irrelevant(self) -> None:
        apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])

    def test_test_dict_with_different_keys_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1, "b": 1}}])


class TestPointerTraversal(unittest.TestCase):
    def test_nested_replace(self) -> None:
        doc = {"a": [{"b": 1}, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/1/b", "value": 3}]), {"a": [{"b": 1}, {"b": 3}]})

    def test_leading_zero_index_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_signed_or_non_numeric_index_rejected(self) -> None:
        for token in ("+1", "-1", "1.0", " 1", "1\n", "x", "١"):
            with self.subTest(token=token):
                with self.assertRaises(PatchError):
                    apply_patch([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])

    def test_index_with_trailing_newline_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/0\n", "value": 0}])

    def test_huge_index_rejected_without_int_conversion_error(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/" + "9" * 5000, "value": 0}])

    def test_traverse_scalar_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_traverse_dash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([[1]], [{"op": "add", "path": "/-/0", "value": 0}])

    def test_missing_intermediate_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "test", "path": "/a/b", "value": 1}])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged_and_raises(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 9},
            {"op": "test", "path": "/b/c", "value": 1},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_success_does_not_alias_input(self) -> None:
        value = {"x": [1]}
        doc = {}
        result = apply_patch(doc, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})
        self.assertEqual(doc, {})

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/k", "value": 1},
            {"op": "replace", "path": "/k", "value": 2},
            {"op": "remove", "path": "/k"},
        ]
        self.assertEqual(apply_patch({}, patch), {})

    def test_patch_operation_instances_accepted(self) -> None:
        ops = [PatchOperation("add", "/a", 1)]
        self.assertEqual(apply_patch({}, ops), {"a": 1})

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(apply_patch([], ({"op": "add", "path": "/-", "value": 1},)), [1])


class TestInputValidation(unittest.TestCase):
    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in ({"op": "remove", "path": "/a"}, "abc", None, 1, {1, 2}):
            with self.subTest(patch=patch):
                with self.assertRaises(TypeError):
                    apply_patch({"a": 1}, patch)

    def test_patch_record_must_be_object(self) -> None:
        for record in ([], "add", None, 1):
            with self.subTest(record=record):
                with self.assertRaises(PatchError):
                    apply_patch({}, [record])

    def test_document_must_be_json_compatible(self) -> None:
        for doc in ({1, 2}, (1,), b"x", object(), {"a": {1: 2}}):
            with self.subTest(doc=doc):
                with self.assertRaises(TypeError):
                    apply_patch(doc, [])

    def test_document_non_finite_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({"a": float("nan")}, [])

    def test_scalar_document_with_empty_patch(self) -> None:
        self.assertEqual(apply_patch(None, []), None)
        self.assertEqual(apply_patch(5, []), 5)

    def test_patch_value_checked_before_any_operation(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "add", "path": "/b", "value": set()}])

    def test_patch_operation_bad_path_type_rejected_at_construction(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation("remove", 3)  # type: ignore[arg-type]

    def test_patch_operation_bad_op_type_rejected_at_construction(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation(None, "/a")  # type: ignore[arg-type]

    def test_patch_operation_requires_value_at_construction(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation("add", "/a")

    def test_patch_operation_rejects_non_json_value_at_construction(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation("add", "/a", value=object())

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(PatchError, ValueError))


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_identical(self) -> None:
        doc = {"list": [1, 2, 3], "k": "v"}
        patch = [
            {"op": "remove", "path": "/list/0"},
            {"op": "add", "path": "/list/-", "value": {"z": 1, "a": 2}},
            {"op": "replace", "path": "/k", "value": "w"},
        ]
        first = apply_patch(doc, patch)
        for _ in range(3):
            self.assertEqual(apply_patch(doc, patch), first)
        self.assertEqual(list(first["list"][-1].keys()), ["z", "a"])


if __name__ == "__main__":
    unittest.main()
