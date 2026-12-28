import copy
import unittest

from repo_ready.d28f_json_patch_213 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
)


class TestParsePatch(unittest.TestCase):
    def test_parses_all_supported_ops(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c", "value": [1]},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="add", path="/a", value=1),
                PatchOperation(op="remove", path="/b", value=None),
                PatchOperation(op="replace", path="/c", value=[1]),
                PatchOperation(op="test", path="", value={}),
            ),
        )

    def test_rejects_non_list_and_empty(self) -> None:
        for patch in ({"op": "add"}, "x", None, ()):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    parse_patch(patch)
        with self.assertRaises(JsonPatchError):
            parse_patch([])

    def test_rejects_malformed_members(self) -> None:
        bad = [
            "add /a",
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"path": "/a", "value": 1},
            {"op": 3, "path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": 5, "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
            {"op": "add", "path": "/a~", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": 2},
            {"op": "add", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
        ]
        for member in bad:
            with self.subTest(member=member):
                with self.assertRaises(JsonPatchError):
                    parse_patch([member])

    def test_rejects_non_finite_and_non_json_values(self) -> None:
        for value in (float("nan"), float("inf"), (1, 2), {1: "x"}, object()):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_error_names_operation_position(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "add", "path": "/a", "value": 1}, {"op": "nope", "path": ""}])

    def test_value_is_copied(self) -> None:
        source = {"k": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": source}])
        source["k"].append(2)
        self.assertEqual(op.value, {"k": [1]})


class TestApplyAdd(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_insert_into_array(self) -> None:
        doc = [1, 3]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])

    def test_append_with_dash(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])

    def test_insert_at_end_index_and_at_front(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/0", "value": 0}]), [0, 1])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [5]}]), [5])

    def test_add_nested(self) -> None:
        doc = {"a": {"b": []}}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": {"c": None}}]),
            {"a": {"b": [{"c": None}]}},
        )

    def test_add_out_of_range_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_into_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


class TestApplyRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])

    def test_remove_dash_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]), {"a": None})

    def test_replace_array_element(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_replace_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_dash_and_out_of_range_fail(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


class TestApplyTest(unittest.TestCase):
    def test_matching_test_passes_through(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)

    def test_mismatch_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_and_float_compare_equal(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_object_key_order_does_not_matter(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}]),
            {"a": 1, "b": 2},
        )

    def test_null_equals_null_and_missing_fails(self) -> None:
        self.assertEqual(apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": None}]), {"a": None})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


class TestPointerEscapes(unittest.TestCase):
    def test_tilde_one_is_slash_and_tilde_zero_is_tilde(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 10}, {"op": "replace", "path": "/m~0n", "value": 20}])
        self.assertEqual(result, {"a/b": 10, "m~n": 20})

    def test_tilde_zero_one_order(self) -> None:
        doc = {"~1": 5}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/~01", "value": 5}]), doc)


class TestArrayIndexes(unittest.TestCase):
    def test_leading_zero_and_sign_rejected(self) -> None:
        for path in ("/01", "/-1", "/+1", "/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch([1, 2], [{"op": "test", "path": path, "value": 1}])

    def test_zero_index_is_valid(self) -> None:
        self.assertEqual(apply_patch([7], [{"op": "test", "path": "/0", "value": 7}]), [7])


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "replace", "path": "/list/0", "value": 9},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_alias_input(self) -> None:
        doc = {"a": {"b": 1}}
        result = apply_patch(doc, [{"op": "add", "path": "/c", "value": [1]}])
        result["a"]["b"] = 99
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_later_test_failure_rolls_back_earlier_ops(self) -> None:
        doc = [1]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/-", "value": 2}, {"op": "test", "path": "/0", "value": 5}])
        self.assertEqual(doc, [1])

    def test_operations_apply_in_order(self) -> None:
        result = apply_patch(
            {"items": []},
            [
                {"op": "add", "path": "/items/-", "value": "a"},
                {"op": "add", "path": "/items/-", "value": "b"},
                {"op": "remove", "path": "/items/0"},
            ],
        )
        self.assertEqual(result, {"items": ["b"]})


class TestApplyInputValidation(unittest.TestCase):
    def test_invalid_document_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": float("nan")}, [{"op": "test", "path": "", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({1: "x"}, [{"op": "test", "path": "", "value": 1}])

    def test_invalid_patch_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, None)

    def test_json_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))


class TestEdgeCases(unittest.TestCase):
    def test_slash_alone_is_empty_key_not_root(self) -> None:
        self.assertEqual(
            apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]),
            {"": 2},
        )

    def test_nested_bool_is_not_number_in_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [True]}, [{"op": "test", "path": "/a", "value": [1]}])

    def test_nested_bool_is_not_number_in_object(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"k": 1}}, [{"op": "test", "path": "/a", "value": {"k": True}}])

    def test_string_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": "1"}])

    def test_list_length_mismatch_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [1]}])

    def test_test_dash_index_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])

    def test_descending_into_scalar_element_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/0/x", "value": 2}])

    def test_index_shifts_after_earlier_remove(self) -> None:
        result = apply_patch(
            [{"v": 1}, {"v": 2}],
            [
                {"op": "remove", "path": "/0"},
                {"op": "test", "path": "/0/v", "value": 2},
            ],
        )
        self.assertEqual(result, [{"v": 2}])

    def test_remove_then_add_same_key(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/a", "value": 2}]),
            {"a": 2},
        )

    def test_non_json_document_nested_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": (1, 2)}, [{"op": "test", "path": "", "value": 1}])


if __name__ == "__main__":
    unittest.main()
