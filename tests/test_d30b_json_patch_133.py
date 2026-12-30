import copy
import unittest

from repo_ready.d30b_json_patch_133 import (
    MAX_DEPTH,
    UNSET,
    JsonPatchApplyError,
    JsonPatchError,
    JsonPatchFormatError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_empty_token_is_allowed(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//x"), ("", "x"))

    def test_escapes_decode_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ("a/b",))
        self.assertEqual(parse_pointer("/m~0n"), ("m~n",))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_escape_rejected(self) -> None:
        for path in ("/a~", "/a~2", "/~"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchFormatError):
                    parse_pointer(path)

    def test_path_must_start_with_slash(self) -> None:
        with self.assertRaises(JsonPatchFormatError):
            parse_pointer("a/b")

    def test_non_string_pointer_rejected(self) -> None:
        for path in (None, 1, ["/a"], b"/a"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchFormatError):
                    parse_pointer(path)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch_is_valid(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_returns_operations_in_order(self) -> None:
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
        self.assertIs(ops[1].value, UNSET)
        self.assertEqual(ops[0].tokens, ("a",))

    def test_patch_must_be_list_or_tuple(self) -> None:
        for patch in (None, {}, "ops", 3, b"", {"op": "remove", "path": "/a"}):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch(patch)

    def test_operation_must_be_object(self) -> None:
        for entry in ([], "add", None, 1):
            with self.subTest(entry=entry):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([entry])

    def test_missing_op_or_path_rejected(self) -> None:
        for entry in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(entry=entry):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([entry])

    def test_unknown_member_rejected(self) -> None:
        with self.assertRaises(JsonPatchFormatError):
            parse_patch([{"op": "remove", "path": "/a", "from": "/b"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(JsonPatchFormatError):
            parse_patch([{"op": "remove", "path": "/a", 1: 2}])

    def test_unsupported_ops_rejected(self) -> None:
        for name in ("move", "copy", "ADD", "", "_add"):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([{"op": name, "path": "/a", "value": 1}])

    def test_op_must_be_string(self) -> None:
        for name in (None, 1, ["add"], ("add",)):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([{"op": name, "path": "/a", "value": 1}])

    def test_remove_with_value_rejected(self) -> None:
        with self.assertRaises(JsonPatchFormatError):
            parse_patch([{"op": "remove", "path": "/a", "value": None}])

    def test_value_required_for_add_replace_test(self) -> None:
        for name in ("add", "replace", "test"):
            with self.subTest(op=name):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([{"op": name, "path": "/a"}])

    def test_null_value_is_a_real_value(self) -> None:
        ops = parse_patch([{"op": "test", "path": "/a", "value": None}])
        self.assertIsNone(ops[0].value)

    def test_path_type_and_format_checked(self) -> None:
        for path in (None, 1, "a", "/a~x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([{"op": "remove", "path": path}])

    def test_value_must_be_json_data(self) -> None:
        bad_values = (
            (1, 2),
            {1, 2},
            b"x",
            object(),
            float("nan"),
            float("inf"),
            {"k": float("-inf")},
            {1: "non-string key"},
            [[object()]],
        )
        for value in bad_values:
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchFormatError):
                    parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_huge_int_value_is_accepted_without_overflow(self) -> None:
        big = 10**400
        ops = parse_patch([{"op": "add", "path": "/a", "value": big}])
        self.assertEqual(ops[0].value, big)

    def test_deep_nesting_rejected(self) -> None:
        value: list = []
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(JsonPatchFormatError):
            parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_cycle_rejected_by_depth_limit(self) -> None:
        value: list = []
        value.append(value)
        with self.assertRaises(JsonPatchFormatError):
            parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_all_errors_share_base_class(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_patch([{"op": "move", "path": "/a"}])
        with self.assertRaises(ValueError):
            parse_patch(None)


class TestApplyAdd(unittest.TestCase):
    def test_add_member_to_object(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]),
            {"a": 5},
        )

    def test_add_to_array_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_to_array_end_with_dash_and_with_length(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2]
        )
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2]
        )

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9]
        )

    def test_add_into_missing_parent_fails(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_index_past_end_fails(self) -> None:
        for path in ("/3", "/-1", "/01", "/x", "/ 1"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchApplyError):
                    apply_patch([1], [{"op": "add", "path": path, "value": 0}])

    def test_add_under_scalar_fails(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])

    def test_added_value_is_copied(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class TestApplyRemove(unittest.TestCase):
    def test_remove_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3]
        )

    def test_remove_missing_member_fails(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_out_of_range_or_dash_fails(self) -> None:
        for path in ("/1", "/-", "/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchApplyError):
                    apply_patch([1], [{"op": "remove", "path": path}])

    def test_remove_root_fails(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


class TestApplyReplace(unittest.TestCase):
    def test_replace_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 7}]),
            {"a": 7},
        )

    def test_replace_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]),
            [0, 2],
        )

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]),
            None,
        )

    def test_replace_missing_fails(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_replace_array_index_out_of_range_fails(self) -> None:
        for path in ("/1", "/-"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchApplyError):
                    apply_patch([1], [{"op": "replace", "path": path, "value": 0}])


class TestApplyTest(unittest.TestCase):
    def test_passing_test_leaves_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, {"b": None}]},
                        [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]),
            {"a": [1, {"b": None}]},
        )

    def test_root_test(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "test", "path": "", "value": [1]}]), [1]
        )

    def test_failing_test_raises(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_missing_target_raises(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_bool_is_not_number(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_int_and_float_compare_numerically(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]),
            {"a": 1},
        )

    def test_null_is_not_missing(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": 0}])
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_object_equality_ignores_key_order_but_not_extra_keys(self) -> None:
        apply_patch({"a": 1, "b": 2},
                    [{"op": "test", "path": "", "value": {"b": 2, "a": 1}}])
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1, "b": 1}}])

    def test_list_length_matters(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch([1, 2], [{"op": "test", "path": "", "value": [1]}])

    def test_string_vs_number_differs(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])


class TestApplyAtomicity(unittest.TestCase):
    def test_input_document_not_mutated_on_success(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/-", "value": 9},
            {"op": "remove", "path": "/b/c"},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [1, 2, 9], "b": {}})

    def test_failure_in_middle_leaves_input_and_raises(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchApplyError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 9},
                {"op": "replace", "path": "/b", "value": 2},
                {"op": "test", "path": "/b", "value": 99},
            ])
        self.assertEqual(doc, snapshot)

    def test_failure_does_not_return_partial_result(self) -> None:
        with self.assertRaises(JsonPatchApplyError):
            apply_patch({"a": 1}, [
                {"op": "remove", "path": "/a"},
                {"op": "remove", "path": "/missing"},
            ])

    def test_operations_apply_in_order(self) -> None:
        self.assertEqual(
            apply_patch([], [
                {"op": "add", "path": "/-", "value": "x"},
                {"op": "add", "path": "/0", "value": "y"},
                {"op": "test", "path": "/1", "value": "x"},
            ]),
            ["y", "x"],
        )

    def test_empty_patch_returns_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)

    def test_invalid_patch_detected_before_any_change(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchFormatError):
            apply_patch(doc, [
                {"op": "remove", "path": "/a"},
                {"op": "move", "path": "/b"},
            ])
        self.assertEqual(doc, {"a": 1})


class TestApplyDocumentValidation(unittest.TestCase):
    def test_invalid_document_rejected(self) -> None:
        for doc in ((1, 2), {1, 2}, float("nan"), {1: 2}, object()):
            with self.subTest(doc=doc):
                with self.assertRaises(JsonPatchFormatError):
                    apply_patch(doc, [])

    def test_patch_none_rejected(self) -> None:
        with self.assertRaises(JsonPatchFormatError):
            apply_patch({}, None)

    def test_tuple_patch_accepted(self) -> None:
        self.assertEqual(
            apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1}
        )

    def test_scalar_document_root_operations(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5}]), 5)
        with self.assertRaises(JsonPatchApplyError):
            apply_patch(5, [{"op": "add", "path": "/a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
