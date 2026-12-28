import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_json_patch_023 import (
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
        self.assertEqual(parse_pointer("/"), ("",))
        self.assertEqual(parse_pointer("//"), ("", ""))

    def test_rejects_malformed(self) -> None:
        for path in ("a", "a/b", "/~", "/~2", "/a~"):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                parse_pointer(path)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_builds_frozen_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a", "extra": "ignored"},
            ]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation("test", "/a", ("a",), 1),
                PatchOperation("remove", "/a", ("a",)),
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            ops[0].op = "add"  # type: ignore[misc]

    def test_supported_operations(self) -> None:
        self.assertEqual(OPERATIONS, ("add", "remove", "replace", "test"))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ("not a list", None),
            ({"op": "add"}, None),
            (["add"], 0),
            ([{"path": "/a"}], 0),
            ([{"op": "move", "path": "/a", "from": "/b"}], 0),
            ([{"op": "copy", "path": "/a", "from": "/b"}], 0),
            ([{"op": "ADD", "path": "/a", "value": 1}], 0),
            ([{"op": "remove"}], 0),
            ([{"op": "remove", "path": 1}], 0),
            ([{"op": "remove", "path": "a"}], 0),
            ([{"op": "add", "path": "/a"}], 0),
            ([{"op": "replace", "path": "/a"}], 0),
            ([{"op": "remove", "path": "/a"}, {"op": "test", "path": "/a"}], 1),
            ([{"op": "add", "path": "/a", "value": float("nan")}], 0),
            ([{"op": "add", "path": "/a", "value": {1: "x"}}], 0),
            ([{"op": "add", "path": "/a", "value": (1, 2)}], 0),
            ([{"op": "add", "path": "/a", "value": {"s": {1, 2}}}], 0),
        ]
        for patch, index in cases:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError) as ctx:
                    parse_patch(patch)  # type: ignore[arg-type]
                self.assertEqual(ctx.exception.index, index)

    def test_error_is_value_error_with_index_prefix(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_patch([{"op": "add", "path": "/a"}])
        self.assertTrue(str(ctx.exception).startswith("operation 0: "))


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_existing_member_replaces(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [3]}]),
            {"a": [3]},
        )

    def test_add_array_boundaries(self) -> None:
        doc = {"x": [1, 2]}
        cases = [
            ("/x/0", [9, 1, 2]),
            ("/x/1", [1, 9, 2]),
            ("/x/2", [1, 2, 9]),
            ("/x/-", [1, 2, 9]),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                patch = [{"op": "add", "path": path, "value": 9}]
                self.assertEqual(apply_patch(doc, patch), {"x": expected})

    def test_add_to_empty_containers(self) -> None:
        for path in ("/0", "/-"):
            with self.subTest(path=path):
                patch = [{"op": "add", "path": path, "value": "a"}]
                self.assertEqual(apply_patch([], patch), ["a"])
        patch = [{"op": "add", "path": "/", "value": 1}]
        self.assertEqual(apply_patch({}, patch), {"": 1})

    def test_add_and_replace_root(self) -> None:
        patch = [{"op": "add", "path": "", "value": [1]}]
        self.assertEqual(apply_patch({"a": 1}, patch), [1])
        patch = [{"op": "replace", "path": "", "value": None}]
        self.assertIsNone(apply_patch([1], patch))

    def test_escaped_member_names(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10})

    def test_remove(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )
        for path, expected in (("/0", [2, 3]), ("/2", [1, 2])):
            with self.subTest(path=path):
                patch = [{"op": "remove", "path": path}]
                self.assertEqual(apply_patch([1, 2, 3], patch), expected)

    def test_replace(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        patch = [{"op": "replace", "path": "/a/b/1", "value": {"c": True}}]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [1, {"c": True}]}})

    def test_replace_with_null(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]),
            {"a": None},
        )

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": None},
            {"op": "test", "path": "", "value": doc},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failures(self) -> None:
        doc = {"t": True, "one": 1, "s": "1", "l": [1, 2], "o": {"a": 1}}
        cases = [
            ("/t", 1),
            ("/one", True),
            ("/s", 1),
            ("/l", [2, 1]),
            ("/l", [1]),
            ("/o", {"a": 1, "b": 2}),
            ("/o", {"a": True}),
            ("/missing", None),
        ]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError) as ctx:
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])
                self.assertEqual(ctx.exception.index, 0)

    def test_operations_apply_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/items", "value": []},
            {"op": "add", "path": "/items/-", "value": "b"},
            {"op": "add", "path": "/items/0", "value": "a"},
            {"op": "test", "path": "/items", "value": ["a", "b"]},
            {"op": "replace", "path": "/items/1", "value": "c"},
            {"op": "remove", "path": "/items/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"items": ["c"]})

    def test_added_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_invalid_targets(self) -> None:
        cases = [
            ({"a": 1}, {"op": "remove", "path": "/b"}),
            ({"a": 1}, {"op": "replace", "path": "/b", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/b/c", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}),
            ({"a": 1}, {"op": "remove", "path": "/a/b"}),
            ({"a": 1}, {"op": "remove", "path": ""}),
            ([1, 2], {"op": "add", "path": "/3", "value": 0}),
            ([1, 2], {"op": "add", "path": "/01", "value": 0}),
            ([1, 2], {"op": "add", "path": "/-1", "value": 0}),
            ([1, 2], {"op": "add", "path": "/x", "value": 0}),
            ([1, 2], {"op": "add", "path": "/١", "value": 0}),
            ([1, 2], {"op": "remove", "path": "/2"}),
            ([1, 2], {"op": "remove", "path": "/-"}),
            ([1, 2], {"op": "replace", "path": "/2", "value": 0}),
            ([1, 2], {"op": "replace", "path": "/-", "value": 0}),
            ([1, 2], {"op": "test", "path": "/-", "value": 0}),
            ([], {"op": "remove", "path": "/0"}),
            ([], {"op": "add", "path": "/1", "value": 0}),
        ]
        for doc, operation in cases:
            with self.subTest(doc=doc, operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [operation])

    def test_rejects_non_json_document(self) -> None:
        for doc in ({1: "a"}, (1, 2), {"x": float("inf")}, object()):
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [])
            self.assertIsNone(ctx.exception.index)


class TestAtomicRollback(unittest.TestCase):
    def test_failure_leaves_document_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": "d"}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a", "value": [1, 2, 3]},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, {"a": [1, 2], "b": {"c": "d"}})

    def test_malformed_later_record_applies_nothing(self) -> None:
        doc = {"a": 1}
        patch = [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_deterministic_across_runs(self) -> None:
        doc = {"z": 1, "a": [3, 2, 1]}
        patch = [
            {"op": "remove", "path": "/a/1"},
            {"op": "add", "path": "/m", "value": {"k": [None, False]}},
        ]
        first = apply_patch(doc, patch)
        self.assertEqual(first, {"z": 1, "a": [3, 1], "m": {"k": [None, False]}})
        self.assertEqual(list(first), ["z", "a", "m"])
        self.assertEqual(apply_patch(doc, patch), first)


if __name__ == "__main__":
    unittest.main()
