import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_083 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_unescapes_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_rejects_malformed(self) -> None:
        for pointer in ("a", "a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_returns_frozen_operations_in_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
            ]
        )
        self.assertEqual(
            operations,
            (
                PatchOperation(op="add", path="/a", tokens=("a",), value=1),
                PatchOperation(op="remove", path="/b", tokens=("b",)),
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            operations[0].op = "test"  # type: ignore[misc]

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_supported_operations(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_rejects_malformed_patch_container(self) -> None:
        for patch in (None, {"op": "add"}, "[]", b"[]", 3):
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as ctx:
                parse_patch(patch)  # type: ignore[arg-type]
            self.assertIsNone(ctx.exception.index)

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            ("not a mapping", "must be a mapping"),
            ({"path": "/a"}, "missing 'op'"),
            ({"op": "move", "path": "/a", "from": "/b"}, "unknown members"),
            ({"op": "copy", "path": "/a"}, "unsupported op"),
            ({"op": "ADD", "path": "/a", "value": 1}, "unsupported op"),
            ({"op": "add", "value": 1}, "missing 'path'"),
            ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
            ({"op": "add", "path": 1, "value": 1}, "must be a string"),
            ({"op": "add", "path": "/a"}, "requires 'value'"),
            ({"op": "replace", "path": "/a"}, "requires 'value'"),
            ({"op": "test", "path": "/a"}, "requires 'value'"),
            ({"op": "remove", "path": "/a", "value": 1}, "does not take 'value'"),
            ({"op": "add", "path": "/a", "value": 1, "extra": 2}, "unknown members"),
            ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
            ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
            ({"op": "add", "path": "/a", "value": {1: "x"}}, "non-string key"),
            ({"op": "add", "path": "/a", "value": (1, 2)}, "non-JSON tuple"),
            ({"op": "add", "path": "/a", "value": [{1, 2}]}, "non-JSON set"),
        ]
        for raw, message in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": None}, raw])
            self.assertEqual(ctx.exception.index, 1)
            self.assertIn(message, str(ctx.exception))
            self.assertTrue(str(ctx.exception).startswith("operation 1: "))

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (operation,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(operation.value, {"x": [1]})


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_rfc_6902_appendix_examples(self) -> None:
        self.assertEqual(
            apply_patch({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}]),
            {"foo": "bar", "baz": "qux"},
        )
        self.assertEqual(
            apply_patch(
                {"foo": ["bar", "baz"]},
                [{"op": "add", "path": "/foo/1", "value": "qux"}],
            ),
            {"foo": ["bar", "qux", "baz"]},
        )
        self.assertEqual(
            apply_patch(
                {"baz": "qux", "foo": "bar"}, [{"op": "remove", "path": "/baz"}]
            ),
            {"foo": "bar"},
        )
        self.assertEqual(
            apply_patch(
                {"foo": ["bar", "qux", "baz"]}, [{"op": "remove", "path": "/foo/1"}]
            ),
            {"foo": ["bar", "baz"]},
        )
        self.assertEqual(
            apply_patch(
                {"baz": "qux", "foo": "bar"},
                [{"op": "replace", "path": "/baz", "value": "boo"}],
            ),
            {"baz": "boo", "foo": "bar"},
        )
        self.assertEqual(
            apply_patch(
                {"baz": "qux", "foo": ["a", 2, "c"]},
                [
                    {"op": "test", "path": "/baz", "value": "qux"},
                    {"op": "test", "path": "/foo/1", "value": 2},
                ],
            ),
            {"baz": "qux", "foo": ["a", 2, "c"]},
        )

    def test_add_existing_member_replaces_it(self) -> None:
        self.assertEqual(
            apply_patch({"foo": "bar"}, [{"op": "add", "path": "/foo", "value": 1}]),
            {"foo": 1},
        )

    def test_add_nested_container(self) -> None:
        self.assertEqual(
            apply_patch(
                {"foo": "bar"},
                [{"op": "add", "path": "/child", "value": {"grandchild": {}}}],
            ),
            {"foo": "bar", "child": {"grandchild": {}}},
        )

    def test_array_append_and_boundaries(self) -> None:
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "add", "path": "/a/0", "value": 0},
            {"op": "add", "path": "/a/4", "value": 4},
        ]
        self.assertEqual(apply_patch({"a": [1, 2]}, patch), {"a": [0, 1, 2, 3, 4]})
        self.assertEqual(
            apply_patch({"a": []}, [{"op": "add", "path": "/a/0", "value": "x"}]),
            {"a": ["x"]},
        )
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2]
        )

    def test_escaped_keys(self) -> None:
        document = {"a/b": 1, "m~n": 2, "": 3}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
            {"op": "test", "path": "/", "value": 3},
        ]
        self.assertEqual(apply_patch(document, patch), {"a/b": 10, "": 3})

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": None}]), None)
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5.0}]), 5)

    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1, {"b": 2}]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/z", "value": 1},
            {"op": "add", "path": "/a", "value": 2},
            {"op": "replace", "path": "/z", "value": 3},
            {"op": "test", "path": "/z", "value": 3},
            {"op": "remove", "path": "/a"},
        ]
        result = apply_patch({}, patch)
        self.assertEqual(list(result.items()), [("z", 3)])
        self.assertEqual(apply_patch({}, patch), result)

    def test_dict_key_order_is_deterministic(self) -> None:
        result = apply_patch(
            {"b": 1, "a": 2},
            [
                {"op": "replace", "path": "/b", "value": 9},
                {"op": "add", "path": "/c", "value": 3},
            ],
        )
        self.assertEqual(list(result), ["b", "a", "c"])

    def test_inserted_values_are_independent(self) -> None:
        value = {"x": [1]}
        patch = [
            {"op": "add", "path": "/a", "value": value},
            {"op": "add", "path": "/b", "value": value},
        ]
        result = apply_patch({}, patch)
        result["a"]["x"].append(2)
        self.assertEqual(result["b"], {"x": [1]})
        self.assertEqual(value, {"x": [1]})

    def test_document_is_not_mutated(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/b/d", "value": 2},
        ]
        apply_patch(document, patch)
        self.assertEqual(document, snapshot)


class TestJsonEquality(unittest.TestCase):
    def check(self, actual: object, expected: object) -> bool:
        try:
            apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])
        except JsonPatchError:
            return False
        return True

    def test_numbers_compare_by_value(self) -> None:
        self.assertTrue(self.check(1, 1.0))
        self.assertTrue(self.check(0, -0.0))
        self.assertFalse(self.check(1, 2))

    def test_booleans_never_equal_numbers(self) -> None:
        self.assertFalse(self.check(True, 1))
        self.assertFalse(self.check(0, False))
        self.assertFalse(self.check([1], [True]))
        self.assertTrue(self.check(False, False))

    def test_null_and_types(self) -> None:
        self.assertTrue(self.check(None, None))
        self.assertFalse(self.check(None, 0))
        self.assertFalse(self.check("1", 1))
        self.assertFalse(self.check([], {}))

    def test_containers(self) -> None:
        self.assertTrue(self.check({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertTrue(self.check({"a": 1, "b": 2}, {"b": 2, "a": 1}))
        self.assertFalse(self.check([1, 2], [2, 1]))
        self.assertFalse(self.check([1], [1, 1]))
        self.assertFalse(self.check({"a": 1}, {"a": 1, "b": 2}))


class TestApplyPatchFailures(unittest.TestCase):
    def assert_fails(
        self, document: object, patch: list[dict], message: str, index: int = 0
    ) -> None:
        snapshot = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(document, patch)
        self.assertEqual(ctx.exception.index, index)
        self.assertIn(message, str(ctx.exception))
        self.assertEqual(document, snapshot)

    def test_missing_targets(self) -> None:
        document = {"a": {"b": 1}, "l": [1]}
        cases = [
            ({"op": "remove", "path": "/x"}, "does not exist"),
            ({"op": "replace", "path": "/x", "value": 1}, "does not exist"),
            ({"op": "test", "path": "/x", "value": 1}, "does not exist"),
            ({"op": "add", "path": "/x/y", "value": 1}, "does not exist"),
            ({"op": "add", "path": "/a/b/c", "value": 1}, "not a container"),
            ({"op": "add", "path": "/l/5/x", "value": 1}, "does not exist"),
        ]
        for operation, message in cases:
            with self.subTest(operation=operation):
                self.assert_fails(document, [operation], message)

    def test_array_index_bounds(self) -> None:
        document = {"l": [1, 2]}
        cases = [
            {"op": "add", "path": "/l/3", "value": 0},
            {"op": "remove", "path": "/l/2"},
            {"op": "replace", "path": "/l/2", "value": 0},
            {"op": "test", "path": "/l/2", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_fails(document, [operation], "out of range")
        self.assert_fails({"l": []}, [{"op": "remove", "path": "/l/0"}], "out of range")

    def test_invalid_array_indices(self) -> None:
        document = {"l": [1, 2]}
        for token in ("01", "-1", "1.0", "x", "", " 1", "١"):
            with self.subTest(token=token):
                operation = {"op": "add", "path": f"/l/{token}", "value": 0}
                self.assert_fails(document, [operation], "invalid array index")
        self.assert_fails(document, [{"op": "remove", "path": "/l/-"}], "only valid")
        operation = {"op": "test", "path": "/l/-/0", "value": 0}
        self.assert_fails(document, [operation], "only valid")

    def test_remove_root_rejected(self) -> None:
        operation = {"op": "remove", "path": ""}
        self.assert_fails({"a": 1}, [operation], "cannot remove the document root")

    def test_failed_test_operation(self) -> None:
        operation = {"op": "test", "path": "/a", "value": 2}
        self.assert_fails({"a": 1}, [operation], "test failed at '/a'")
        operation = {"op": "test", "path": "", "value": {}}
        self.assert_fails({"a": 1}, [operation], "test failed at ''")

    def test_atomic_rollback_after_partial_application(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/new", "value": 1},
        ]
        message = "operation 2: path '/new' does not exist"
        self.assert_fails(document, patch, message, index=2)

    def test_validation_happens_before_application(self) -> None:
        document = {"a": 1}
        patch = [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b"}]
        self.assert_fails(document, patch, "unsupported op 'move'", index=1)

    def test_rejects_non_json_document(self) -> None:
        for document in ({"a": (1,)}, {1: "a"}, float("nan"), object()):
            with self.subTest(document=document), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(document, [])
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
