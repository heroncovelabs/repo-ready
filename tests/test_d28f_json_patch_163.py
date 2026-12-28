import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_163 import (
    JsonPatchError,
    PatchOperation,
    apply_patch,
    parse_patch,
    parse_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple(self) -> None:
        self.assertEqual(parse_pointer(""), ())
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("/a/0/b"), ("a", "0", "b"))

    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_invalid(self) -> None:
        for bad in ("a", "/a~2", "/a~", 5, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_returns_typed_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"path": "/b", "value": [1], "op": "add"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("test", "/a", 1),
                PatchOperation("remove", "/a"),
                PatchOperation("add", "/b", [1]),
            ),
        )

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_patch_must_be_sequence(self) -> None:
        for bad in ({"op": "remove", "path": "/a"}, "[]", b"[]", 3, None):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            ["not an object"],
            [{"path": "/a"}],
            [{"op": "move", "path": "/a", "from": "/b"}],
            [{"op": "ADD", "path": "/a", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "replace", "value": 1}],
            [{"op": "remove", "path": "/a", "value": 1}],
            [{"op": "test", "path": "/a", "value": 1, "extra": True}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "add", "path": 7, "value": 1}],
            [{"op": "add", "path": "/a", "value": float("nan")}],
            [{"op": "add", "path": "/a", "value": {1: "x"}}],
            [{"op": "add", "path": "/a", "value": {1, 2}}],
        ]
        for patch in cases:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError) as ctx:
                parse_patch(patch)
            self.assertEqual(ctx.exception.index, 0)

    def test_error_reports_index(self) -> None:
        with self.assertRaises(JsonPatchError) as ctx:
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertIn("operation 1", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestApplyPatch(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
        doc = {"a": {"b": [1, 3]}}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/c", "value": "x"},
                {"op": "add", "path": "/a/b/1", "value": 2},
                {"op": "add", "path": "/a/b/-", "value": 4},
                {"op": "add", "path": "/a/b/0", "value": 0},
                {"op": "add", "path": "/a/b/5", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": {"b": [0, 1, 2, 3, 4, 5], "c": "x"}})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}])
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [{"op": "replace", "path": "/a", "value": None}, {"op": "replace", "path": "/b/1", "value": {"x": 1}}],
        )
        self.assertEqual(result, {"a": None, "b": [1, {"x": 1}]})

    def test_whole_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(None, [{"op": "add", "path": "", "value": {}}]), {})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}]), {"a": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_empty_key_and_escaped_keys(self) -> None:
        doc = {"": 0, "a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "test", "path": "/", "value": 0},
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "remove", "path": "/m~0n"},
            ],
        )
        self.assertEqual(result, {"": 0, "a/b": 10})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_input_never_mutated(self) -> None:
        doc = {"a": [1, 2]}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}]
        snapshot = copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["v"]["nested"].append(2)
        self.assertEqual(doc, {"a": [1, 2]})
        self.assertEqual(value, {"nested": [1]})
        self.assertEqual(patch, snapshot)

    def test_atomic_rollback_on_failure(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "remove", "path": "/list/0"},
            {"op": "add", "path": "/new", "value": True},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "test", "path": "/a", "value": 2}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertIn("test failed", str(ctx.exception))
        self.assertEqual(doc, {"a": 1})

    def test_test_semantics(self) -> None:
        doc = {"n": 1, "f": 1.0, "t": True, "o": {"x": 1, "y": [1, 2]}, "z": None, "s": "1"}
        passing = [
            ("/n", 1.0),
            ("/f", 1),
            ("/t", True),
            ("/o", {"y": [1, 2], "x": 1}),
            ("/z", None),
            ("/s", "1"),
        ]
        for path, value in passing:
            with self.subTest(path=path, value=value):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])
        failing = [
            ("/n", True),
            ("/t", 1),
            ("/s", 1),
            ("/z", False),
            ("/o", {"x": 1, "y": [2, 1]}),
            ("/o", {"x": 1}),
            ("/o/y", [1, 2, 3]),
        ]
        for path, value in failing:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_array_index_boundaries(self) -> None:
        doc = [10, 20]
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/2", "value": 30}]), [10, 20, 30])
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/1"}]), [10])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        bad = [
            {"op": "add", "path": "/3", "value": 0},
            {"op": "remove", "path": "/2"},
            {"op": "replace", "path": "/2", "value": 0},
            {"op": "remove", "path": "/-"},
            {"op": "replace", "path": "/-", "value": 0},
            {"op": "test", "path": "/-", "value": 0},
            {"op": "remove", "path": "/01"},
            {"op": "remove", "path": "/-1"},
            {"op": "remove", "path": "/+1"},
            {"op": "remove", "path": "/1.0"},
            {"op": "remove", "path": "/"},
            {"op": "remove", "path": "/١"},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])

    def test_missing_paths(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        bad = [
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "remove", "path": "/a/c"},
            {"op": "replace", "path": "/c", "value": 1},
            {"op": "test", "path": "/a/c", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "test", "path": "/a/b/c", "value": 1},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_invalid_document(self) -> None:
        for bad in ({"a": {1, 2}}, {1: "x"}, [float("inf")], object()):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                apply_patch(bad, [])

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 1, 2]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/1"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), ["b", "a", "c"])

    def test_accepts_generator_patch(self) -> None:
        patch = ({"op": "add", "path": f"/{k}", "value": k} for k in ("x", "y"))
        self.assertEqual(apply_patch({}, patch), {"x": "x", "y": "y"})


if __name__ == "__main__":
    unittest.main()
