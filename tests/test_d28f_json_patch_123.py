import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_123 import (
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

    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "a/b", "/~", "/~2", "/a~"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_parses_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a", "extra": "ignored"},
            ]
        )
        self.assertEqual(ops, (PatchOperation("test", "/a", 1), PatchOperation("remove", "/a")))

    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/x"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/y"  # type: ignore[misc]

    def test_malformed_operations(self) -> None:
        cases = [
            "not an object",
            {"path": "/a"},
            {"op": "add"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": 1, "path": "/a"},
            {"op": "add", "path": 3, "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": None}, raw])
            self.assertEqual(ctx.exception.index, 1)

    def test_patch_must_be_list(self) -> None:
        for bad in ({"op": "add"}, "[]", None, 5):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError) as ctx:
                parse_patch(bad)  # type: ignore[arg-type]
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch([{"op": "nope", "path": ""}])


class TestApplyPatch(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": True}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/0", "value": 0},
                {"op": "add", "path": "/a/5", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [0, 1, 2, 3, 4, 5], "b": {"c": True}})
        self.assertEqual(list(result), ["a", "b"])

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        result = apply_patch(doc, [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}])
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace_keeps_key_order(self) -> None:
        result = apply_patch({"x": 1, "y": 2}, [{"op": "replace", "path": "/x", "value": [9]}])
        self.assertEqual(list(result.items()), [("x", [9]), ("y", 2)])
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": None}]), [1, None])

    def test_root_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(None, [{"op": "add", "path": "", "value": {"k": "v"}}]), {"k": "v"})
        self.assertEqual(apply_patch(3, [{"op": "test", "path": "", "value": 3.0}]), 3)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_escaped_and_empty_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2, "": 3}
        patch = [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/m~0n", "value": 20},
            {"op": "remove", "path": "/"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 1, "m~n": 20})

    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [{"b": 1}]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_accepts_operation_instances(self) -> None:
        patch = [PatchOperation("add", "/a", 1), {"op": "test", "path": "/a", "value": 1}]
        self.assertEqual(apply_patch({}, patch), {"a": 1})

    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": value}])
        self.assertEqual(doc, {"a": {"b": [1]}})
        result["a"]["b"][1]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_atomic_rollback_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": {"c": "d"}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/missing", "value": 0},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_failed_test_rolls_back(self) -> None:
        doc = {"v": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "replace", "path": "/v", "value": 2}, {"op": "test", "path": "/v", "value": 1}])
        self.assertIn("test failed", str(ctx.exception))
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"v": 1})

    def test_validation_happens_before_application(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_test_operation_json_semantics(self) -> None:
        doc = {"n": 1, "f": 1.5, "t": True, "o": {"x": 1, "y": [1, {"z": None}]}, "s": "1"}
        passing = [
            ("/n", 1.0),
            ("/f", 1.5),
            ("/t", True),
            ("/o", {"y": [1, {"z": None}], "x": 1}),
            ("/s", "1"),
        ]
        for path, value in passing:
            with self.subTest(path=path):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])
        failing = [
            ("/n", True),
            ("/t", 1),
            ("/s", 1),
            ("/n", "1"),
            ("/o", {"x": 1}),
            ("/o/y", [1]),
            ("/o/y/1/z", False),
        ]
        for path, value in failing:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_array_index_boundaries(self) -> None:
        doc = [10, 20, 30]
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/2"}]), [10, 20])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/3", "value": 40}]), [10, 20, 30, 40])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        bad = [
            {"op": "add", "path": "/4", "value": 0},
            {"op": "remove", "path": "/3"},
            {"op": "replace", "path": "/3", "value": 0},
            {"op": "test", "path": "/3", "value": 0},
            {"op": "remove", "path": "/-"},
            {"op": "replace", "path": "/-", "value": 0},
            {"op": "add", "path": "/01", "value": 0},
            {"op": "remove", "path": "/-1"},
            {"op": "remove", "path": "/1.0"},
            {"op": "remove", "path": "/١"},
            {"op": "remove", "path": "/"},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])

    def test_missing_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        bad = [
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "test", "path": "/x", "value": 1},
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/a/b/c", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "test", "path": "/s/0", "value": "t"},
        ]
        for operation in bad:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])

    def test_rejects_non_json_document(self) -> None:
        for bad in ({1: "a"}, {"a": (1, 2)}, float("inf"), object()):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(bad, [])
            self.assertIsNone(ctx.exception.index)

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 1]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "add", "path": "/a/1", "value": 2}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(list(first.items()), list(second.items()))
        self.assertEqual(list(first), ["b", "a", "c"])


if __name__ == "__main__":
    unittest.main()
