import copy
import dataclasses
import math
import unittest

from repo_ready.d29a_json_patch_173 import (
    ADD,
    MAX_DEPTH,
    OPERATIONS,
    REMOVE,
    REPLACE,
    TEST,
    UNSET,
    PatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))
        self.assertEqual(parse_pointer("/"), ("",))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_invalid_tilde_escape_rejected(self) -> None:
        for path in ("/a~", "/a~2", "/~"):
            with self.subTest(path=path):
                with self.assertRaises(PatchError):
                    parse_pointer(path)

    def test_wrong_type_rejected(self) -> None:
        for path in (None, 1, b"/a", ["/a"]):
            with self.subTest(path=path):
                with self.assertRaises(TypeError):
                    parse_pointer(path)  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_is_frozen_dataclass(self) -> None:
        op = PatchOperation(ADD, "/a", 1)
        self.assertTrue(dataclasses.is_dataclass(op))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_remove_has_no_value(self) -> None:
        self.assertIs(PatchOperation(REMOVE, "/a").value, UNSET)

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation(REMOVE, "/a", 1)

    def test_add_replace_test_require_value(self) -> None:
        for op in (ADD, REPLACE, TEST):
            with self.subTest(op=op):
                with self.assertRaises(PatchError):
                    PatchOperation(op, "/a")

    def test_none_is_a_valid_value(self) -> None:
        self.assertIsNone(PatchOperation(ADD, "/a", None).value)

    def test_unsupported_operation_rejected(self) -> None:
        for op in ("move", "copy", "ADD", "", "remove "):
            with self.subTest(op=op):
                with self.assertRaises(PatchError):
                    PatchOperation(op, "/a", 1)

    def test_wrong_op_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(None, "/a", 1)  # type: ignore[arg-type]

    def test_wrong_path_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(ADD, ["/a"], 1)  # type: ignore[arg-type]

    def test_invalid_pointer_rejected(self) -> None:
        with self.assertRaises(PatchError):
            PatchOperation(ADD, "a", 1)

    def test_non_finite_float_value_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(PatchError):
                    PatchOperation(ADD, "/a", value)

    def test_unsupported_value_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(ADD, "/a", {1, 2})

    def test_non_string_object_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchOperation(ADD, "/a", {1: "x"})

    def test_cyclic_value_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(PatchError):
            PatchOperation(ADD, "/a", cyclic)

    def test_too_deep_value_rejected(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(PatchError):
            PatchOperation(ADD, "/a", value)

    def test_large_integer_accepted(self) -> None:
        big = 10**400
        self.assertEqual(PatchOperation(ADD, "/a", big).value, big)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_dict_and_operation_inputs(self) -> None:
        ops = parse_patch(
            [{"op": "add", "path": "/a", "value": 1}, PatchOperation(REMOVE, "/b")]
        )
        self.assertEqual(
            ops, (PatchOperation(ADD, "/a", 1), PatchOperation(REMOVE, "/b"))
        )

    def test_tuple_accepted(self) -> None:
        self.assertEqual(len(parse_patch(({"op": "remove", "path": "/a"},))), 1)

    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in ({"op": "remove", "path": "/a"}, "abc", None, 3):
            with self.subTest(patch=patch):
                with self.assertRaises(TypeError):
                    parse_patch(patch)  # type: ignore[arg-type]

    def test_item_must_be_dict_or_operation(self) -> None:
        for item in (["add", "/a"], "add", None, 1):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    parse_patch([item])

    def test_missing_op_or_path_rejected(self) -> None:
        for item in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}, {}):
            with self.subTest(item=item):
                with self.assertRaises(PatchError) as ctx:
                    parse_patch([item])
                self.assertEqual(ctx.exception.index, 0)

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_remove_with_value_key_rejected(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/a", "value": 1}])
        self.assertEqual(ctx.exception.index, 1)

    def test_unsupported_op_reports_index(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": "move", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)

    def test_non_str_op_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch([{"op": 1, "path": "/a"}])


class TestAdd(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_existing_member_replaces(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_add_array_at_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_array_dash_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_add_array_index_beyond_length_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_null_value(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_add_to_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_with_escaped_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]), {"a/b": 1})


class TestRemove(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_array_dash_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]), [0, 2])

    def test_replace_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_at_length_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")


class TestTest(unittest.TestCase):
    def test_matching_value_passes(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": "c"}]}, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]), {"a": [1, {"b": "c"}]})

    def test_mismatch_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_missing_path_fails(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_number_equality_int_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_null_equals_null_only(self) -> None:
        apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": None}])

    def test_root_test(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}])

    def test_dict_key_order_irrelevant(self) -> None:
        self.assertTrue(json_equal({"a": 1, "b": 2}, {"b": 2, "a": 1}))

    def test_list_order_matters(self) -> None:
        self.assertFalse(json_equal([1, 2], [2, 1]))

    def test_different_types_not_equal(self) -> None:
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal([], {}))
        self.assertFalse(json_equal(None, ""))


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})

    def test_result_does_not_alias_patch_value(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_sequential_operations_see_earlier_changes(self) -> None:
        result = apply_patch(
            {},
            [
                {"op": "add", "path": "/a", "value": []},
                {"op": "add", "path": "/a/-", "value": 1},
                {"op": "test", "path": "/a/0", "value": 1},
            ],
        )
        self.assertEqual(result, {"a": [1]})

    def test_error_message_names_operation(self) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch({}, [{"op": "remove", "path": "/x"}])
        self.assertIn("operation 0", str(ctx.exception))
        self.assertEqual(ctx.exception.index, 0)


class TestDocumentValidation(unittest.TestCase):
    def test_empty_document_and_empty_patch(self) -> None:
        self.assertEqual(apply_patch({}, []), {})
        self.assertEqual(apply_patch([], []), [])
        self.assertIsNone(apply_patch(None, []))

    def test_document_with_non_json_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({"a": object()}, [])

    def test_document_with_nan_rejected(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": math.nan}, [])

    def test_document_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({1: "a"}, [])

    def test_document_must_not_be_cyclic(self) -> None:
        doc: dict = {}
        doc["self"] = doc
        with self.assertRaises(PatchError):
            apply_patch(doc, [])

    def test_patch_type_checked_before_document(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch({}, "not-a-list")

    def test_tuple_document_rejected(self) -> None:
        with self.assertRaises(TypeError):
            apply_patch((1, 2), [])

    def test_large_integers_round_trip(self) -> None:
        big = 2**300
        result = apply_patch({"n": big}, [{"op": "add", "path": "/m", "value": -big}])
        self.assertEqual(result, {"n": big, "m": -big})

    def test_large_integer_compared_with_float(self) -> None:
        self.assertFalse(json_equal(10**400, 1.0))
        self.assertFalse(json_equal(10**400, 1e308))

    def test_escaped_keys_in_document(self) -> None:
        result = apply_patch({"a~b": 1, "c/d": 2}, [{"op": "replace", "path": "/c~1d", "value": 3}])
        self.assertEqual(result, {"a~b": 1, "c/d": 3})


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        doc = {"list": [3, 1, 2], "k": "v"}
        patch = [
            {"op": "remove", "path": "/list/0"},
            {"op": "add", "path": "/list/-", "value": 9},
            {"op": "test", "path": "/k", "value": "v"},
        ]
        runs = {repr(apply_patch(doc, patch)) for _ in range(5)}
        self.assertEqual(runs, {"{'list': [1, 2, 9], 'k': 'v'}"})


if __name__ == "__main__":
    unittest.main()
