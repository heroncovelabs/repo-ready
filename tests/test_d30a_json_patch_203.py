import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_json_patch_203 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_tokens_and_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_tokens(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/"), ("a", ""))

    def test_invalid_pointers(self) -> None:
        for bad in ["a", "a/b", "/~", "/~2", "/a~", "/~a", "/x/~/y"]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string(self) -> None:
        for bad in [None, 1, ["/a"], b"/a"]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestPatchOperation(unittest.TestCase):
    def test_frozen_and_tokens(self) -> None:
        operation = PatchOperation(op="add", path="/a~1b", value=1)
        self.assertEqual(operation.tokens, ("a/b",))
        with self.assertRaises(FrozenInstanceError):
            operation.op = "remove"  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="move", path="/a")
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="a", value=1)
        with self.assertRaises(JsonPatchError):
            PatchOperation(op="add", path="/a", value=float("nan"))


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_preserves_order(self) -> None:
        operations = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "add", "path": "/b", "value": None},
                {"op": "replace", "path": "", "value": {}},
            ]
        )
        self.assertEqual([o.op for o in operations], ["test", "remove", "add", "replace"])
        self.assertIsNone(operations[2].value)

    def test_rejects_non_list(self) -> None:
        for bad in [None, {}, "[]", 3, {"op": "add"}]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            ["op", "add"],
            {},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": None, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
        ]
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch([bad])  # type: ignore[list-item]

    def test_rejects_non_json_values(self) -> None:
        for bad in [float("nan"), float("inf"), -float("inf"), {1: "a"}, (1, 2), {"x": {1, 2}}, [object()]]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])


class TestJsonEqual(unittest.TestCase):
    def test_booleans_are_not_numbers(self) -> None:
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(False, False))

    def test_numbers_and_containers(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, {"b": None}]}, {"a": [1.0, {"b": None}]}))
        self.assertFalse(json_equal([1, 2], [2, 1]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(json_equal([True], [1]))
        self.assertFalse(json_equal("1", 1))
        self.assertFalse(json_equal(None, 0))


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        document = {"a": [1]}
        result = apply_patch(document, [])
        self.assertEqual(result, document)
        self.assertIsNot(result, document)
        self.assertIsNot(result["a"], document["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_array_positions(self) -> None:
        document = {"xs": [1, 2]}
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/xs/0", "value": 0}]), {"xs": [0, 1, 2]})
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/xs/1", "value": 9}]), {"xs": [1, 9, 2]})
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/xs/2", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch(document, [{"op": "add", "path": "/xs/-", "value": 3}]), {"xs": [1, 2, 3]})
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])

    def test_add_root_and_empty_key(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}])
        self.assertEqual(result, {"a/b~c": True})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [2]}]), {"a": [2]})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])
        self.assertEqual(apply_patch(3, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_test_success(self) -> None:
        document = {"a": {"b": [1, None, "c"]}}
        patch = [
            {"op": "test", "path": "/a/b/0", "value": 1},
            {"op": "test", "path": "/a/b", "value": [1, None, "c"]},
            {"op": "test", "path": "", "value": document},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_failures(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", True),
            ({"a": True}, "/a", 1),
            ({"a": 1}, "/b", 1),
            ({"a": [1]}, "/a/1", 1),
        ]
        for document, path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/xs", "value": []},
            {"op": "add", "path": "/xs/-", "value": "a"},
            {"op": "add", "path": "/xs/-", "value": "b"},
            {"op": "replace", "path": "/xs/0", "value": "z"},
            {"op": "test", "path": "/xs", "value": ["z", "b"]},
            {"op": "remove", "path": "/xs/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"xs": ["z"]})

    def test_inserted_value_is_copied(self) -> None:
        value = {"inner": [1]}
        patch = [
            {"op": "add", "path": "/a", "value": value},
            {"op": "add", "path": "/a/inner/-", "value": 2},
        ]
        result = apply_patch({}, patch)
        self.assertEqual(result, {"a": {"inner": [1, 2]}})
        self.assertEqual(value, {"inner": [1]})

    def test_invalid_array_indices(self) -> None:
        cases = [
            ("add", "/xs/3"),
            ("add", "/xs/01"),
            ("add", "/xs/-1"),
            ("add", "/xs/+1"),
            ("add", "/xs/1.0"),
            ("add", "/xs/"),
            ("add", "/xs/ 1"),
            ("add", "/xs/1\n"),
            ("remove", "/xs/2"),
            ("remove", "/xs/-"),
            ("replace", "/xs/2"),
            ("replace", "/xs/-"),
            ("test", "/xs/-"),
        ]
        for op, path in cases:
            operation = {"op": op, "path": path}
            if op != "remove":
                operation["value"] = 0
            with self.subTest(op=op, path=path), self.assertRaises(JsonPatchError):
                apply_patch({"xs": [1, 2]}, [operation])

    def test_missing_targets(self) -> None:
        cases = [
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "add", "path": "/a/child", "value": 1},
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": ""},
        ]
        for operation in cases:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, [operation])

    def test_rejects_non_json_document(self) -> None:
        for bad in [{1: "a"}, (1,), {"a": float("nan")}, object()]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_atomic_rollback_on_failure(self) -> None:
        document = {"a": 1, "xs": [1, 2]}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/xs/0"},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 3 \(test\)"):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        document = {"xs": [{"n": 1}]}
        snapshot = copy.deepcopy(document)
        result = apply_patch(document, [{"op": "replace", "path": "/xs/0/n", "value": 2}])
        self.assertEqual(result, {"xs": [{"n": 2}]})
        self.assertEqual(document, snapshot)

    def test_validation_happens_before_any_operation(self) -> None:
        document = {"a": 1}
        with self.assertRaisesRegex(JsonPatchError, r"operation 1"):
            apply_patch(document, [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}])
        self.assertEqual(document, {"a": 1})

    def test_deterministic(self) -> None:
        document = {"b": 1, "a": [3, 2, 1]}
        patch = [{"op": "add", "path": "/c", "value": {"y": 1, "x": 2}}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(document, patch)
        second = apply_patch(document, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["b", "a", "c"])
        self.assertEqual(list(first["c"]), ["y", "x"])


if __name__ == "__main__":
    unittest.main()
