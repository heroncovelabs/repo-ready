import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_203 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty_tuple(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_splits_and_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "start with '/'"):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~", "/~2", "/~~01"):
            with self.subTest(pointer=pointer), self.assertRaisesRegex(JsonPatchError, "escape"):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "must be a string"):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_returns_frozen_operations_in_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b/0"},
            ]
        )
        self.assertEqual(
            operations,
            (
                PatchOperation(op="add", path="/a", tokens=("a",), value=1),
                PatchOperation(op="remove", path="/b/0", tokens=("b", "0")),
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            operations[0].op = "remove"  # type: ignore[misc]

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_operations_constant(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})

    def test_ignores_unknown_members(self) -> None:
        (operation,) = parse_patch([{"op": "remove", "path": "/a", "extra": True}])
        self.assertEqual(operation.op, "remove")

    def test_rejects_non_sequence_patch(self) -> None:
        for patch in ("add", b"x", {"op": "add"}, None, 3):
            with self.subTest(patch=patch), self.assertRaisesRegex(
                JsonPatchError, "must be a sequence"
            ):
                parse_patch(patch)  # type: ignore[arg-type]

    def test_rejects_malformed_records_with_index(self) -> None:
        cases = [
            (["nope"], "operation 0: must be a mapping"),
            ([{"path": "/a"}], "operation 0: unsupported op None"),
            ([{"op": "move", "path": "/a", "from": "/b"}], "unsupported op 'move'"),
            ([{"op": "ADD", "path": "/a", "value": 1}], "unsupported op 'ADD'"),
            ([{"op": "remove"}], "operation 0: missing 'path'"),
            ([{"op": "remove", "path": 5}], "pointer must be a string"),
            ([{"op": "remove", "path": "a"}], "start with '/'"),
            ([{"op": "test", "path": "/a"}], "'test' requires 'value'"),
            (
                [{"op": "test", "path": "/a", "value": 1}, {"op": "add", "path": "/a"}],
                "operation 1: 'add' requires 'value'",
            ),
        ]
        for patch, message in cases:
            with self.subTest(patch=patch), self.assertRaisesRegex(JsonPatchError, message):
                parse_patch(patch)

    def test_rejects_non_json_values(self) -> None:
        for value in (float("nan"), float("inf"), {1: "a"}, (1, 2), {"a": {1, 2}}, object()):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": value}])

    def test_error_carries_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertIsInstance(ctx.exception, ValueError)


class TestApplyPatch(unittest.TestCase):
    def test_rfc_add_member(self) -> None:
        result = apply_patch({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}])
        self.assertEqual(result, {"foo": "bar", "baz": "qux"})

    def test_add_into_array_and_append(self) -> None:
        patch = [
            {"op": "add", "path": "/foo/1", "value": "qux"},
            {"op": "add", "path": "/foo/-", "value": "end"},
            {"op": "add", "path": "/foo/0", "value": "start"},
        ]
        result = apply_patch({"foo": ["bar", "baz"]}, patch)
        self.assertEqual(result, {"foo": ["start", "bar", "qux", "baz", "end"]})

    def test_add_at_array_length_boundary(self) -> None:
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])

    def test_add_replaces_existing_member(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}])
        self.assertEqual(result, {"a": [2]})

    def test_add_with_escaped_and_empty_keys(self) -> None:
        patch = [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
            {"op": "add", "path": "/", "value": 3},
        ]
        self.assertEqual(apply_patch({}, patch), {"a/b": 1, "m~n": 2, "": 3})

    def test_remove(self) -> None:
        doc = {"a": {"b": 1, "c": 2}, "list": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/list/2"}]
        self.assertEqual(apply_patch(doc, patch), {"a": {"c": 2}, "list": [1, 2]})

    def test_replace(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": None},
            {"op": "replace", "path": "/list/1", "value": {"x": True}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": None, "list": [1, {"x": True}]})

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1.0, "flag": False, "none": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/flag", "value": False},
            {"op": "test", "path": "/none", "value": None},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_uses_json_equality(self) -> None:
        cases = [
            (True, 1),
            (0, False),
            ("1", 1),
            (None, False),
            ([1, 2], [2, 1]),
            ([1], [1, 1]),
            ({"a": 1}, {"a": 1, "b": 2}),
            ({"a": True}, {"a": 1}),
        ]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected), self.assertRaisesRegex(
                JsonPatchError, "test failed"
            ):
                apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(None, [{"op": "add", "path": "", "value": {"a": 1}}]), {"a": 1})
        with self.assertRaisesRegex(JsonPatchError, "cannot remove the document root"):
            apply_patch({}, [{"op": "remove", "path": ""}])

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_added_value_is_not_shared(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(1)
        self.assertEqual(value, {"x": []})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": {}},
            {"op": "add", "path": "/a/b", "value": [0]},
            {"op": "replace", "path": "/a/b/0", "value": 1},
            {"op": "test", "path": "/a", "value": {"b": [1]}},
            {"op": "remove", "path": "/a/b"},
        ]
        self.assertEqual(apply_patch({}, patch), {"a": {}})

    def test_failures(self) -> None:
        doc = {"obj": {"k": 1}, "arr": [1, 2], "num": 5}
        cases = [
            ({"op": "remove", "path": "/missing"}, "member 'missing' not found"),
            ({"op": "replace", "path": "/missing", "value": 1}, "not found"),
            ({"op": "add", "path": "/missing/x", "value": 1}, "not found"),
            ({"op": "test", "path": "/missing", "value": 1}, "not found"),
            ({"op": "remove", "path": "/arr/2"}, "index 2 out of range"),
            ({"op": "replace", "path": "/arr/2", "value": 0}, "out of range"),
            ({"op": "add", "path": "/arr/3", "value": 0}, "index 3 out of range"),
            ({"op": "remove", "path": "/arr/-"}, "'-' is only valid for 'add'"),
            ({"op": "add", "path": "/arr/01", "value": 0}, "invalid array index '01'"),
            ({"op": "add", "path": "/arr/-1", "value": 0}, "invalid array index"),
            ({"op": "add", "path": "/arr/x", "value": 0}, "invalid array index"),
            ({"op": "add", "path": "/arr/١", "value": 0}, "invalid array index"),
            ({"op": "add", "path": "/num/x", "value": 0}, "cannot add into int"),
            ({"op": "remove", "path": "/num/x"}, "cannot remove from int"),
            ({"op": "replace", "path": "/num/x", "value": 0}, "cannot replace in int"),
            ({"op": "test", "path": "/num/x/y", "value": 0}, "cannot traverse into int"),
        ]
        for operation, message in cases:
            with self.subTest(operation=operation), self.assertRaisesRegex(
                JsonPatchError, message
            ):
                apply_patch(doc, [operation])

    def test_atomic_rollback_leaves_input_untouched(self) -> None:
        doc = {"a": 1, "list": [1, 2, 3], "nested": {"k": "v"}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "add", "path": "/nested/new", "value": True},
            {"op": "test", "path": "/a", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertTrue(str(ctx.exception).startswith("operation 3:"))
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"list": [1, 2]}
        result = apply_patch(doc, [{"op": "remove", "path": "/list/0"}])
        self.assertEqual(result, {"list": [2]})
        self.assertEqual(doc, {"list": [1, 2]})

    def test_malformed_patch_rejected_before_applying(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1: unsupported op"):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "copy"}])

    def test_rejects_non_json_document(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "document contains non-JSON type set"):
            apply_patch({"a": {1}}, [])

    def test_deterministic(self) -> None:
        doc = {"b": [3, 1], "a": {}}
        patch = [
            {"op": "add", "path": "/a/z", "value": 1},
            {"op": "add", "path": "/a/y", "value": 2},
            {"op": "add", "path": "/b/1", "value": 2},
        ]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first["a"]), ["z", "y"])
        self.assertEqual(first["b"], [3, 2, 1])


if __name__ == "__main__":
    unittest.main()
