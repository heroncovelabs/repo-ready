import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_203 import (
    OPERATIONS,
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), ())

    def test_splits_and_unescapes(self) -> None:
        self.assertEqual(parse_pointer("/a/b"), ("a", "b"))
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/"), ("a", ""))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ["a", "a/b", " /a", "/a~", "/a~2", "/~x", "/a~/b"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in [None, 1, ["a"], b"/a"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_returns_typed_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "add", "path": "/b~1c", "value": [1]},
            ]
        )
        self.assertEqual([op.op for op in ops], ["test", "remove", "add"])
        self.assertEqual(ops[1], PatchOperation(op="remove", path="/a", tokens=("a",)))
        self.assertEqual(ops[2].tokens, ("b/c",))
        self.assertEqual(ops[2].value, [1])

    def test_operations_are_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_value_is_copied(self) -> None:
        value = {"x": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})

    def test_supported_operations(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_rejects_non_list_patch(self) -> None:
        for patch in [None, "[]", b"[]", {"op": "add"}, 3]:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as ctx:
                parse_patch(patch)  # type: ignore[arg-type]
            self.assertIsNone(ctx.exception.index)

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": 1, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
            {"op": "remove", "path": ""},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": [float("-inf")]},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"x": {1, 2}}},
            {"op": "add", "path": "/a", "value": b"x"},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": None}, raw])
            self.assertEqual(ctx.exception.index, 1)
            self.assertTrue(str(ctx.exception).startswith("operation 1: "))


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_to_object(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_overwrites_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_to_array_boundaries(self) -> None:
        doc = [1, 2]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/0", "value": 0}]), [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/-", "value": 3}]), [1, 2, 3])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]), ["x"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "x"}]), ["x"])

    def test_add_nested_and_escaped_keys(self) -> None:
        doc = {"a/b": {"m~n": []}}
        patch = [{"op": "add", "path": "/a~1b/m~0n/-", "value": {"k": None}}]
        self.assertEqual(apply_patch(doc, patch), {"a/b": {"m~n": [{"k": None}]}})

    def test_add_empty_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_add_and_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": None}]), None)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/0"}]), [2, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": [2]}]), {"a": [2]})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 3}]), [1, 3])

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": None, "t": True, "f": 1.5}
        patch = [
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
            {"op": "test", "path": "/a/1/b", "value": "c"},
            {"op": "test", "path": "/n", "value": None},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/f", "value": 1.5},
            {"op": "test", "path": "/a/0", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failures(self) -> None:
        cases = [
            ({"a": 1}, "/a", 2),
            ({"a": 1}, "/a", "1"),
            ({"a": 1}, "/a", True),
            ({"a": True}, "/a", 1),
            ({"a": False}, "/a", 0),
            ({"a": 0}, "/a", None),
            ({"a": [1, 2]}, "/a", [2, 1]),
            ({"a": [1]}, "/a", [1, 1]),
            ({"a": {"x": 1}}, "/a", {"x": 1, "y": 2}),
            ({"a": {"x": 1}}, "/a", {"x": True}),
            ({"a": [1]}, "/a", {"0": 1}),
            ({"a": 1}, "/b", 1),
        ]
        for doc, path, value in cases:
            with self.subTest(doc=doc, path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/items", "value": []},
            {"op": "add", "path": "/items/-", "value": "a"},
            {"op": "add", "path": "/items/0", "value": "b"},
            {"op": "replace", "path": "/items/1", "value": "c"},
            {"op": "test", "path": "/items", "value": ["b", "c"]},
            {"op": "remove", "path": "/old"},
        ]
        self.assertEqual(apply_patch({"old": 1}, patch), {"items": ["b", "c"]})

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 2]}
        patch = [{"op": "add", "path": "/c", "value": {"z": 1}}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(doc, patch)
        self.assertEqual(first, apply_patch(doc, patch))
        self.assertEqual(list(first), ["b", "a", "c"])

    def test_added_values_are_not_shared(self) -> None:
        value = {"x": []}
        patch = [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["x"].append(1)
        self.assertEqual(result["b"], {"x": []})
        self.assertEqual(value, {"x": []})

    def test_unresolvable_paths(self) -> None:
        cases = [
            ({}, {"op": "add", "path": "/a/b", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}),
            ({"a": "s"}, {"op": "add", "path": "/a/0", "value": 1}),
            ({}, {"op": "remove", "path": "/a"}),
            ({}, {"op": "replace", "path": "/a", "value": 1}),
            ([1], {"op": "add", "path": "/2", "value": 1}),
            ([1], {"op": "remove", "path": "/1"}),
            ([], {"op": "remove", "path": "/0"}),
            ([1], {"op": "replace", "path": "/1", "value": 1}),
            ([1], {"op": "test", "path": "/1", "value": 1}),
            ([1], {"op": "remove", "path": "/-"}),
            ([1], {"op": "replace", "path": "/-", "value": 1}),
            ([1], {"op": "test", "path": "/-", "value": 1}),
            ([1], {"op": "add", "path": "/01", "value": 1}),
            ([1], {"op": "add", "path": "/-1", "value": 1}),
            ([1], {"op": "add", "path": "/+1", "value": 1}),
            ([1], {"op": "add", "path": "/ 0", "value": 1}),
            ([1], {"op": "add", "path": "/0 ", "value": 1}),
            ([1], {"op": "add", "path": "/0\n", "value": 1}),
            ([1], {"op": "add", "path": "/١", "value": 1}),
            ([1], {"op": "add", "path": "/1.0", "value": 1}),
            ([1], {"op": "add", "path": "/", "value": 1}),
            ([[1]], {"op": "add", "path": "/-/0", "value": 1}),
            ([[1]], {"op": "add", "path": "/00/0", "value": 1}),
            ([[1]], {"op": "add", "path": "/1/0", "value": 1}),
        ]
        for doc, raw in cases:
            with self.subTest(doc=doc, raw=raw), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [raw])
            self.assertEqual(ctx.exception.index, 0)

    def test_failure_is_atomic(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "test", "path": "/a/0", "value": 1},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, original)

    def test_validation_happens_before_any_operation(self) -> None:
        doc = {"a": 1}
        patch = [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_rejects_non_json_document(self) -> None:
        for doc in [{1: "a"}, {"a": float("nan")}, (1,), {"a": object()}, [b"x"]]:
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [])
            self.assertIsNone(ctx.exception.index)

    def test_scalar_documents(self) -> None:
        self.assertEqual(apply_patch(5, [{"op": "test", "path": "", "value": 5.0}]), 5)
        with self.assertRaises(JsonPatchError):
            apply_patch(5, [{"op": "add", "path": "/a", "value": 1}])

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/missing"}])


if __name__ == "__main__":
    unittest.main()
