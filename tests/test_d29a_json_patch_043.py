import dataclasses
import unittest

from repo_ready.d29a_json_patch_043 import (
    MISSING,
    InvalidPatchError,
    JsonPatchError,
    PatchOperation,
    PatchOperationError,
    apply_patch,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


class TestParsePointer(unittest.TestCase):
    def test_empty_pointer_is_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))

    def test_escapes_are_unescaped_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_token_is_valid(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))

    def test_missing_leading_slash_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_pointer("a/b")

    def test_bad_tilde_escape_rejected(self) -> None:
        for bad in ("/a~", "/a~2", "/~"):
            with self.subTest(pointer=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)

    def test_non_string_pointer_rejected(self) -> None:
        for bad in (None, 3, ["/a"], b"/a"):
            with self.subTest(pointer=bad), self.assertRaises(InvalidPatchError):
                parse_pointer(bad)


class TestValidateJsonValue(unittest.TestCase):
    def test_accepts_plain_json(self) -> None:
        validate_json_value({"a": [1, 2.5, "x", None, True, {"b": False}]})
        validate_json_value(10**400)  # big ints are fine, no float conversion

    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad), self.assertRaises(InvalidPatchError):
                validate_json_value(bad)

    def test_rejects_non_json_types(self) -> None:
        for bad in ((1, 2), {1, 2}, b"x", object(), {"a": (1,)}):
            with self.subTest(value=bad), self.assertRaises(InvalidPatchError):
                validate_json_value(bad)

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(InvalidPatchError):
            validate_json_value({1: "x"})

    def test_rejects_excessive_depth(self) -> None:
        deep: list = []
        node = deep
        for _ in range(600):
            child: list = []
            node.append(child)
            node = child
        with self.assertRaises(InvalidPatchError):
            validate_json_value(deep)


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_parses_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("add", "/a", 1),
                PatchOperation("remove", "/b"),
            ),
        )

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "abc", None, 5):
            with self.subTest(patch=bad), self.assertRaises(InvalidPatchError):
                parse_patch(bad)

    def test_record_must_be_object(self) -> None:
        for bad in ([], "add", None, 3):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_missing_op_or_path(self) -> None:
        for bad in ({"path": "/a", "value": 1}, {"op": "add", "value": 1}):
            with self.subTest(record=bad), self.assertRaises(InvalidPatchError):
                parse_patch([bad])

    def test_unknown_op_rejected(self) -> None:
        for bad in ("move", "copy", "ADD", "", None, ["add"], 1):
            with self.subTest(op=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": bad, "path": "", "value": 1}])

    def test_value_required_for_add_replace_test(self) -> None:
        for op in ("add", "replace", "test"):
            with self.subTest(op=op), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": op, "path": "/a"}])

    def test_null_value_is_a_real_value(self) -> None:
        ops = parse_patch([{"op": "replace", "path": "/a", "value": None}])
        self.assertIsNone(ops[0].value)

    def test_remove_rejects_value(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", "value": 1}])

    def test_unexpected_members_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])

    def test_non_string_member_name_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "/a", 1: "x"}])

    def test_invalid_path_type_rejected(self) -> None:
        for bad in (None, 1, ["/a"]):
            with self.subTest(path=bad), self.assertRaises(InvalidPatchError):
                parse_patch([{"op": "remove", "path": bad}])

    def test_invalid_pointer_in_record_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "remove", "path": "a"}])

    def test_non_json_value_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": float("nan")}])
        with self.assertRaises(InvalidPatchError):
            parse_patch([{"op": "add", "path": "/a", "value": (1,)}])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaises(InvalidPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": ""}])
        self.assertIn("operation 1", str(ctx.exception))


class TestPatchOperationDataclass(unittest.TestCase):
    def test_is_frozen(self) -> None:
        op = PatchOperation("remove", "/a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_direct_construction_validates(self) -> None:
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("remove", "/a", 1)
        with self.assertRaises(InvalidPatchError):
            PatchOperation("nope", "/a")
        with self.assertRaises(InvalidPatchError):
            PatchOperation("add", 7, 1)

    def test_missing_sentinel_is_default_for_remove(self) -> None:
        self.assertIs(PatchOperation("remove", "/a").value, MISSING)

    def test_accepts_prebuilt_operations_in_patch(self) -> None:
        ops = parse_patch([PatchOperation("add", "/x", 1)])
        self.assertEqual(ops, (PatchOperation("add", "/x", 1),))


class TestAddOperation(unittest.TestCase):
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

    def test_add_array_insert_at_index(self) -> None:
        self.assertEqual(
            apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2, 3],
        )

    def test_add_array_append_with_dash(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]),
            [1, 2],
        )

    def test_add_array_at_length_is_allowed(self) -> None:
        self.assertEqual(
            apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]),
            [1, 2],
        )

    def test_add_array_past_length_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])

    def test_add_array_bad_index_tokens_rejected(self) -> None:
        for bad in ("-1", "01", "x", "1.0", " 1"):
            with self.subTest(token=bad), self.assertRaises(PatchOperationError):
                apply_patch([1], [{"op": "add", "path": "/" + bad, "value": 2}])

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]),
            [1],
        )

    def test_add_missing_parent_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_under_scalar_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_add_escaped_key(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}]),
            {"a/b": 1},
        )


class TestRemoveOperation(unittest.TestCase):
    def test_remove_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]),
            {"b": 2},
        )

    def test_remove_array_element_shifts(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]),
            [1, 3],
        )

    def test_remove_missing_member_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_remove_array_out_of_range_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/1"}])
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "remove", "path": "/-"}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_remove_null_valued_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": None}, [{"op": "remove", "path": "/a"}]),
            {},
        )


class TestReplaceOperation(unittest.TestCase):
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

    def test_replace_missing_target_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])
        with self.assertRaises(PatchOperationError):
            apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_replace_root(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": None}]),
            None,
        )


class TestTestOperation(unittest.TestCase):
    def test_passes_on_equal_value(self) -> None:
        doc = {"a": [1, {"b": "x"}]}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]),
            doc,
        )

    def test_fails_on_different_value(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])

    def test_bool_is_not_equal_to_number(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_null_and_string_are_distinct(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": None}, [{"op": "test", "path": "/a", "value": "null"}])
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": "1"}, [{"op": "test", "path": "/a", "value": 1}])

    def test_numeric_equality_int_float(self) -> None:
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}])

    def test_object_key_sets_must_match(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {}}])
        with self.assertRaises(PatchOperationError):
            apply_patch(
                {"a": {"x": 1}},
                [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}],
            )

    def test_array_length_must_match(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])

    def test_missing_target_rejected(self) -> None:
        with self.assertRaises(PatchOperationError):
            apply_patch({}, [{"op": "test", "path": "/a", "value": None}])

    def test_root_test(self) -> None:
        apply_patch([1], [{"op": "test", "path": "", "value": [1]}])


class TestAtomicityAndImmutability(unittest.TestCase):
    def test_failure_leaves_input_unchanged(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b/c", "value": 99},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(PatchOperationError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_error_names_failing_operation(self) -> None:
        with self.assertRaises(PatchOperationError) as ctx:
            apply_patch(
                {"a": 1},
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertIn("operation 1", str(ctx.exception))
        self.assertIn("test", str(ctx.exception))

    def test_result_does_not_alias_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        result["a"].append(2)
        self.assertEqual(doc, {"a": [1]})

    def test_added_value_is_copied_from_patch(self) -> None:
        value = {"list": [1]}
        patch = [{"op": "add", "path": "/x", "value": value}]
        result = apply_patch({}, patch)
        result["x"]["list"].append(2)
        self.assertEqual(value, {"list": [1]})
        self.assertEqual(patch[0]["value"], {"list": [1]})

    def test_operations_apply_sequentially(self) -> None:
        result = apply_patch(
            {"a": 1},
            [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "replace", "path": "/b", "value": 3},
                {"op": "remove", "path": "/a"},
                {"op": "test", "path": "/b", "value": 3},
            ],
        )
        self.assertEqual(result, {"b": 3})

    def test_empty_patch_returns_copy(self) -> None:
        doc = [{"a": 1}]
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)


class TestInvalidInputs(unittest.TestCase):
    def test_invalid_document_rejected(self) -> None:
        for bad in ((1,), {1, 2}, float("nan"), object()):
            with self.subTest(document=bad), self.assertRaises(InvalidPatchError):
                apply_patch(bad, [])

    def test_invalid_patch_rejected_before_applying(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, "bogus"])

    def test_patch_none_rejected(self) -> None:
        with self.assertRaises(InvalidPatchError):
            apply_patch({}, None)

    def test_all_library_errors_are_json_patch_errors(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "remove", "path": "/x"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "x", "path": ""}])

    def test_invalid_patch_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, "nope")


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_match(self) -> None:
        doc = {"z": 1, "a": [1, 2, 3]}
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/m", "value": {"k": "v"}},
        ]
        first = apply_patch(doc, patch)
        for _ in range(5):
            self.assertEqual(apply_patch(doc, patch), first)
        self.assertEqual(list(first.keys()), ["z", "a", "m"])


if __name__ == "__main__":
    unittest.main()
