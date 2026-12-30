import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_063 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_paths(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ("a/b", "c~d"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "a/b", "/a~", "/a~2", "/~x", "/a/~", " /a"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_non_string_pointer(self) -> None:
        for bad in (None, 1, ["a"], b"/a"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_parses_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "add", "path": "/c~1d", "value": [1]},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="test", path="/a", tokens=("a",), value=1),
                PatchOperation(op="remove", path="/b", tokens=("b",)),
                PatchOperation(op="add", path="/c~1d", tokens=("c/d",), value=[1]),
            ),
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())
        self.assertEqual(parse_patch(()), ())

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.op = "add"  # type: ignore[misc]

    def test_value_is_copied(self) -> None:
        value = {"k": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["k"].append(2)
        self.assertEqual(op.value, {"k": [1]})

    def test_null_value_is_allowed(self) -> None:
        (op,) = parse_patch([{"op": "replace", "path": "/a", "value": None}])
        self.assertIsNone(op.value)

    def test_patch_must_be_a_list(self) -> None:
        for bad in (None, "[]", b"[]", {"op": "add"}, 3):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_operations(self) -> None:
        cases = [
            "add",
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "from": "/a", "path": "/b"},
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": None, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": [float("inf")]},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "remove", "path": "/ok"}, raw])  # type: ignore[list-item]
            self.assertEqual(ctx.exception.index, 1)


class TestApplyPatch(unittest.TestCase):
    def test_add_to_object(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]), {"a": 9})

    def test_add_to_array(self) -> None:
        doc = {"x": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/0", "value": 0}]), {"x": [0, 1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/1", "value": 9}]), {"x": [1, 9, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/3", "value": 4}]), {"x": [1, 2, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/-", "value": 4}]), {"x": [1, 2, 3, 4]})
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]), ["a"])

    def test_add_with_escaped_and_empty_keys(self) -> None:
        patch = [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
            {"op": "add", "path": "/", "value": 3},
        ]
        self.assertEqual(apply_patch({}, patch), {"a/b": 1, "m~n": 2, "": 3})

    def test_add_nested(self) -> None:
        doc = {"a": {"b": [{"c": 1}]}}
        patch = [{"op": "add", "path": "/a/b/0/d", "value": {"e": None}}]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [{"c": 1, "d": {"e": None}}]}})

    def test_add_and_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "s"}]), "s")

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/0"}]), {"a": []})

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]), {"a": None})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": 1.5, "t": True, "z": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/a/1/b", "value": "x"},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": 1.5},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/z", "value": None},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_fails(self) -> None:
        doc = {"n": 1, "t": True, "s": "1", "z": None, "a": [1, 2], "o": {"k": 1}}
        cases = [
            ("/n", 2),
            ("/n", True),
            ("/t", 1),
            ("/s", 1),
            ("/z", False),
            ("/z", 0),
            ("/a", [2, 1]),
            ("/a", [1]),
            ("/o", {"k": 1, "j": 2}),
            ("/o", {"k": True}),
            ("/missing", None),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_sequential_operations(self) -> None:
        doc = {"items": ["a", "b"], "meta": {"count": 2}}
        patch = [
            {"op": "test", "path": "/meta/count", "value": 2},
            {"op": "add", "path": "/items/-", "value": "c"},
            {"op": "replace", "path": "/meta/count", "value": 3},
            {"op": "remove", "path": "/items/0"},
            {"op": "test", "path": "/items", "value": ["b", "c"]},
        ]
        self.assertEqual(apply_patch(doc, patch), {"items": ["b", "c"], "meta": {"count": 3}})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_input_document_is_never_modified(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/b/c"}])
        self.assertEqual(doc, {"a": [1, 2], "b": {"c": 1}})

    def test_added_value_is_not_shared_with_patch(self) -> None:
        value = {"k": []}
        patch = [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}]
        result = apply_patch({}, patch)
        result["a"]["k"].append(1)
        self.assertEqual(result["b"], {"k": []})
        self.assertEqual(value, {"k": []})

    def test_atomic_rollback_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "replace", "path": "/b", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, {"a": [1, 2], "b": 1})

    def test_failed_test_rolls_back(self) -> None:
        doc = {"v": 1}
        patch = [{"op": "replace", "path": "/v", "value": 2}, {"op": "test", "path": "/v", "value": 1}]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"v": 1})

    def test_malformed_patch_validated_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_array_index_errors(self) -> None:
        doc = {"x": [1, 2, 3]}
        cases = [
            {"op": "add", "path": "/x/4", "value": 0},
            {"op": "add", "path": "/x/01", "value": 0},
            {"op": "add", "path": "/x/-1", "value": 0},
            {"op": "add", "path": "/x/+1", "value": 0},
            {"op": "add", "path": "/x/ 1", "value": 0},
            {"op": "add", "path": "/x/1\n", "value": 0},
            {"op": "add", "path": "/x/", "value": 0},
            {"op": "add", "path": "/x/a", "value": 0},
            {"op": "add", "path": "/x/1.0", "value": 0},
            {"op": "remove", "path": "/x/3"},
            {"op": "remove", "path": "/x/-"},
            {"op": "replace", "path": "/x/3", "value": 0},
            {"op": "replace", "path": "/x/-", "value": 0},
            {"op": "test", "path": "/x/-", "value": 0},
            {"op": "add", "path": "/x/-/0", "value": 0},
        ]
        for op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_path_errors(self) -> None:
        doc = {"a": {"b": 1}, "s": "text", "n": None}
        cases = [
            {"op": "add", "path": "/missing/x", "value": 0},
            {"op": "remove", "path": "/missing"},
            {"op": "remove", "path": "/a/c"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "add", "path": "/n/x", "value": 0},
            {"op": "remove", "path": "/a/b/c"},
            {"op": "remove", "path": ""},
        ]
        for op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_invalid_document(self) -> None:
        for bad in ({"a": float("nan")}, {1: "x"}, (1, 2), {"a": object()}):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_scalar_documents(self) -> None:
        for doc in (None, True, 0, 1.5, "", "s"):
            with self.subTest(doc=doc):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": "", "value": doc}]), doc)

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 1, 2]}
        patch = [{"op": "add", "path": "/c", "value": {"y": 1, "x": 2}}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["b", "a", "c"])
        self.assertEqual(list(first["c"]), ["y", "x"])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(JsonPatchError, ValueError))
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
