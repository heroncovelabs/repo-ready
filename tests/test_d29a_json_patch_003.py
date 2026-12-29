import dataclasses
import unittest

from repo_ready.d29a_json_patch_003 import (
    SUPPORTED_OPS,
    InvalidDocumentError,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    UNSET,
    apply_patch,
    json_equal,
    parse_patch,
)


class TestErrorHierarchy(unittest.TestCase):
    def test_errors_derive_from_base_and_value_error(self) -> None:
        for cls in (InvalidPatchError, InvalidDocumentError, PatchApplicationError):
            self.assertTrue(issubclass(cls, JsonPatchError))
        self.assertTrue(issubclass(JsonPatchError, ValueError))

    def test_application_error_carries_location(self) -> None:
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch({}, [{"op": "remove", "path": "/missing"}])
        self.assertEqual(ctx.exception.index, 0)
        self.assertEqual(ctx.exception.op, "remove")
        self.assertEqual(ctx.exception.path, "/missing")


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_inserts_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_end_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_index_equal_to_length_is_allowed(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_index_past_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/x", "value": None}]), {"x": None})

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_parent_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_index_out_of_range_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_end_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)


class TestTest(unittest.TestCase):
    def test_test_passes_and_keeps_document(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1]}]), {"a": [1]})

    def test_test_mismatch_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_test_missing_target_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_test_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1])

    def test_test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])

    def test_test_int_equals_float(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_test_object_ignores_member_order(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1, "y": 2}}, [{"op": "test", "path": "/a", "value": {"y": 2, "x": 1}}]),
            {"a": {"x": 1, "y": 2}},
        )


class TestJsonEqual(unittest.TestCase):
    def test_null_is_not_zero_or_empty(self) -> None:
        self.assertFalse(json_equal(None, 0))
        self.assertFalse(json_equal(None, ""))
        self.assertFalse(json_equal(None, []))

    def test_false_is_not_zero(self) -> None:
        self.assertFalse(json_equal(False, 0))

    def test_list_length_matters(self) -> None:
        self.assertFalse(json_equal([1], [1, 1]))

    def test_object_key_set_matters(self) -> None:
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_nested_equal(self) -> None:
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))


class TestAtomicity(unittest.TestCase):
    def test_failure_midway_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = {"a": [1, 2], "b": {"c": 3}}
        ops = [
            {"op": "add", "path": "/a/-", "value": 9},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a", "value": [0]},
        ]
        with self.assertRaises(PatchApplicationError) as ctx:
            apply_patch(doc, ops)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": []}])
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/x", "value": value}])
        result["x"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch([], [
            {"op": "add", "path": "/-", "value": "a"},
            {"op": "add", "path": "/-", "value": "b"},
            {"op": "remove", "path": "/0"},
        ])
        self.assertEqual(result, ["b"])

    def test_empty_operations_return_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_empty_operations_on_scalar_document(self) -> None:
        self.assertIsNone(apply_patch(None, []))

    def test_accepts_patch_operation_instances(self) -> None:
        ops = parse_patch([{"op": "add", "path": "/b", "value": 1}])
        self.assertEqual(apply_patch({}, ops), {"b": 1})

    def test_mixing_instances_and_records_fails(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(InvalidPatchError):
            apply_patch({"a": 1}, [op, {"op": "remove", "path": "/a"}])

    def test_operations_must_be_sequence(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "remove", b"x", None, 3):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                apply_patch({"a": 1}, bad)

    def test_operations_as_tuple(self) -> None:
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1})


class TestPointerEscapes(unittest.TestCase):
    def test_tilde_one_is_slash(self) -> None:
        self.assertEqual(apply_patch({"a/b": 1}, [{"op": "replace", "path": "/a~1b", "value": 2}]), {"a/b": 2})

    def test_tilde_zero_is_tilde(self) -> None:
        self.assertEqual(apply_patch({"m~n": 1}, [{"op": "replace", "path": "/m~0n", "value": 2}]), {"m~n": 2})

    def test_escape_order_is_not_confused(self) -> None:
        # "~01" must decode to "~1", not to "/".
        self.assertEqual(apply_patch({"~1": 1}, [{"op": "replace", "path": "/~01", "value": 2}]), {"~1": 2})

    def test_empty_key_via_single_slash(self) -> None:
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_invalid_tilde_escape_rejected(self) -> None:
        for path in ("/a~", "/a~2", "/~"):
            with self.subTest(path=path), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "remove", "path": path}])


class TestArrayIndexValidation(unittest.TestCase):
    def test_leading_zero_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/01", "value": 0}])

    def test_negative_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1, 2], [{"op": "replace", "path": "/-1", "value": 0}])

    def test_non_numeric_index_rejected(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "add", "path": "/x", "value": 0}])

    def test_huge_index_is_out_of_range_not_overflow(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([1], [{"op": "replace", "path": "/" + "9" * 400, "value": 0}])

    def test_index_zero_on_empty_array_add(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])

    def test_index_zero_on_empty_array_replace_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch([], [{"op": "replace", "path": "/0", "value": 1}])


class TestParsePatch(unittest.TestCase):
    def test_empty_list_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_returns_frozen_operations_in_order(self) -> None:
        ops = parse_patch([{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b", "value": 1}])
        self.assertEqual(ops, (PatchOperation("remove", "/a"), PatchOperation("add", "/b", 1)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ops[0].path = "/x"  # type: ignore[misc]

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "[]", None, (), 0):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_record_must_be_mapping(self) -> None:
        for bad in ([["remove", "/a"]], "remove", None, 1):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_missing_op_or_path_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"path": "/a", "value": 1}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove"}])

    def test_unknown_member_rejected_even_when_harmless(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "extra": 1}])

    def test_non_str_key_in_record_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_unsupported_ops_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", "replace ", None, 1, ["add"]):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a", "value": 1}])

    def test_supported_ops_constant(self) -> None:
        self.assertEqual(SUPPORTED_OPS, ("add", "remove", "replace", "test"))

    def test_path_must_be_str(self) -> None:
        for bad in (None, 1, ["/a"], b"/a"):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "remove", "path": bad}])

    def test_path_must_start_with_slash(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "a"}])

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_null_value_is_a_value(self) -> None:
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": None}])
        self.assertTrue(op.has_value)
        self.assertIsNone(op.value)

    def test_error_names_operation_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/b"}])
        self.assertIn("operation 1", str(ctx.exception))


class TestPatchOperation(unittest.TestCase):
    def test_remove_has_no_value(self) -> None:
        op = PatchOperation("remove", "/a")
        self.assertIs(op.value, UNSET)
        self.assertFalse(op.has_value)

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("move", "/a", 1)

    def test_value_must_be_json(self) -> None:
        for bad in ((1, 2), {1, 2}, float("nan"), float("inf"), object(), {"a": b"x"}):
            with self.subTest(bad=bad), self.assertRaises(InvalidPatchError):
                PatchOperation("add", "/a", bad)

    def test_value_rejects_huge_int_without_overflow(self) -> None:
        op = PatchOperation("add", "/a", 10 ** 400)
        self.assertEqual(op.value, 10 ** 400)

    def test_value_rejects_cycle(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", cyclic)

    def test_value_rejects_excessive_depth(self) -> None:
        deep: object = []
        for _ in range(1000):
            deep = [deep]
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", deep)

    def test_value_rejects_non_str_dict_key(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a", {1: "x"})


class TestDocumentValidation(unittest.TestCase):
    def test_document_must_be_json(self) -> None:
        for bad in ((1,), {1}, float("nan"), object()):
            with self.subTest(bad=bad), self.assertRaises(InvalidDocumentError):
                apply_patch(bad, [])

    def test_document_cycle_rejected(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(InvalidDocumentError):
            apply_patch(cyclic, [])

    def test_shared_but_acyclic_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(apply_patch({"a": shared, "b": shared}, []), {"a": [1], "b": [1]})

    def test_scalar_document_root_add(self) -> None:
        self.assertEqual(apply_patch(None, [{"op": "add", "path": "", "value": 1}]), 1)

    def test_scalar_document_child_add_fails(self) -> None:
        with self.assertRaises(PatchApplicationError):
            apply_patch(5, [{"op": "add", "path": "/a", "value": 1}])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"list": [3, 1, 2], "obj": {"z": 1, "a": 2}}
        ops = [
            {"op": "remove", "path": "/list/0"},
            {"op": "add", "path": "/obj/m", "value": [None, True]},
            {"op": "test", "path": "/list", "value": [1, 2]},
        ]
        first = apply_patch(doc, ops)
        for _ in range(3):
            self.assertEqual(apply_patch(doc, ops), first)
        self.assertEqual(list(first["obj"]), ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
