import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_163 import (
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

    def test_unescapes_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ("a/b", "m~n", "~1"))

    def test_rejects_malformed(self) -> None:
        for bad in ["a", "a/b", "/~", "/a~2", "/~a", "/x~"]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_rejects_non_string(self) -> None:
        for bad in [None, 0, ["a"], b"/a"]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_builds_frozen_operations(self) -> None:
        ops = parse_patch(
            [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}]
        )
        self.assertEqual(
            ops,
            (
                PatchOperation(op="add", path="/a", tokens=("a",), value=1),
                PatchOperation(op="remove", path="/b", tokens=("b",)),
            ),
        )
        with self.assertRaises(FrozenInstanceError):
            ops[0].op = "remove"  # type: ignore[misc]

    def test_rejects_non_list_patch(self) -> None:
        for bad in [None, "[]", {"op": "add"}, 3, iter([])]:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "not a record",
            None,
            [("op", "add")],
            {},
            {"path": "/a", "value": 1},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": None, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a", "value": float("nan")},
            {"op": "add", "path": "/a", "value": float("inf")},
            {"op": "add", "path": "/a", "value": {1: "x"}},
            {"op": "add", "path": "/a", "value": (1, 2)},
            {"op": "add", "path": "/a", "value": {"s": {1, 2}}},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(JsonPatchError):
                parse_patch([record])

    def test_error_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            parse_patch([{"op": "remove", "path": "/a"}, {"op": "nope", "path": "/a"}])

    def test_rejects_cyclic_value(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(JsonPatchError, "cyclic"):
            parse_patch([{"op": "add", "path": "/a", "value": cyclic}])

    def test_shared_non_cyclic_value_is_accepted(self) -> None:
        shared = [1]
        parse_patch([{"op": "add", "path": "/a", "value": [shared, shared]}])


class TestApplyPatchHappyPaths(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member_appends_in_order(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}])
        self.assertEqual(list(result.items()), [("a", 1), ("b", 2)])

    def test_add_existing_member_replaces(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}]),
            {"a": [2]},
        )

    def test_add_array_positions(self) -> None:
        doc = {"x": ["b"]}
        patch = [
            {"op": "add", "path": "/x/0", "value": "a"},
            {"op": "add", "path": "/x/2", "value": "c"},
            {"op": "add", "path": "/x/-", "value": "d"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"x": ["a", "b", "c", "d"]})

    def test_add_to_empty_array_and_object(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": {"b": [0, 1]}}
        patch = [
            {"op": "replace", "path": "/a/b/1", "value": None},
            {"op": "replace", "path": "/a/b/0", "value": {"k": "v"}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [{"k": "v"}, None]}})

    def test_whole_document_operations(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch(1, [{"op": "add", "path": "", "value": "x"}]), "x")
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "", "value": {"a": 1}}]), {"a": 1})

    def test_escaped_member_names(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "replace", "path": "/m~0n", "value": 3},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 1, "m~n": 3})

    def test_numeric_member_name_on_object(self) -> None:
        self.assertEqual(
            apply_patch({"01": 1}, [{"op": "replace", "path": "/01", "value": 2}]),
            {"01": 2},
        )

    def test_test_semantics(self) -> None:
        doc = {"n": 1, "f": 1.0, "b": True, "o": {"x": 1, "y": 2}, "z": None}
        passing = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": 1},
            {"op": "test", "path": "/b", "value": True},
            {"op": "test", "path": "/o", "value": {"y": 2, "x": 1}},
            {"op": "test", "path": "/z", "value": None},
        ]
        self.assertEqual(apply_patch(doc, passing), doc)
        failing = [
            {"op": "test", "path": "/n", "value": True},
            {"op": "test", "path": "/b", "value": 1},
            {"op": "test", "path": "/n", "value": "1"},
            {"op": "test", "path": "/o", "value": {"x": 1}},
            {"op": "test", "path": "/z", "value": False},
            {"op": "test", "path": "/o", "value": [1, 2]},
        ]
        for op in failing:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_value_is_copied_into_result(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        value["k"].append(2)
        self.assertEqual(result, {"v": {"k": [1]}})

    def test_deterministic(self) -> None:
        doc = {"b": 1, "a": [3, 2]}
        patch = [{"op": "add", "path": "/c", "value": 0}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(doc, patch)
        self.assertEqual(first, apply_patch(doc, patch))
        self.assertEqual(list(first), ["b", "a", "c"])


class TestApplyPatchFailures(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_atomic_rollback(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/missing", "value": 0},
        ]
        self.assert_fails(doc, patch)
        self.assertEqual(doc, {"a": [1, 2], "b": {"c": 1}})

    def test_failed_test_rolls_back(self) -> None:
        self.assert_fails(
            {"a": 1},
            [{"op": "replace", "path": "/a", "value": 2}, {"op": "test", "path": "/a", "value": 1}],
        )

    def test_error_names_failing_operation(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"operation 1 \(remove\)"):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "remove", "path": "/x"}])

    def test_missing_targets(self) -> None:
        doc = {"a": {"b": 1}, "l": [1]}
        for op in [
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "test", "path": "/x", "value": 1},
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/a/b/c", "value": 1},
            {"op": "remove", "path": "/a/b/c"},
        ]:
            with self.subTest(op=op):
                self.assert_fails(doc, [op])

    def test_array_index_boundaries(self) -> None:
        doc = [10, 20]
        for op in [
            {"op": "add", "path": "/3", "value": 0},
            {"op": "remove", "path": "/2"},
            {"op": "replace", "path": "/2", "value": 0},
            {"op": "test", "path": "/2", "value": 0},
            {"op": "remove", "path": "/-"},
            {"op": "replace", "path": "/-", "value": 0},
            {"op": "test", "path": "/-", "value": 0},
            {"op": "remove", "path": "/-/0"},
        ]:
            with self.subTest(op=op):
                self.assert_fails(doc, [op])
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/1"}]), [10])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/2", "value": 30}]), [10, 20, 30])

    def test_malformed_array_indices(self) -> None:
        doc = [0, 1, 2]
        for token in ["01", "00", "-1", "+1", "1.0", " 1", "1 ", "1\n", "", "a", "١", "1e0"]:
            with self.subTest(token=token):
                self.assert_fails(doc, [{"op": "replace", "path": "/" + token, "value": 9}])
                self.assert_fails(doc, [{"op": "add", "path": "/" + token, "value": 9}])

    def test_scalar_parents(self) -> None:
        for op in [
            {"op": "add", "path": "/a/b", "value": 1},
            {"op": "remove", "path": "/a/b"},
            {"op": "test", "path": "/a/0", "value": 1},
            {"op": "add", "path": "/a/b/c", "value": 1},
        ]:
            with self.subTest(op=op):
                self.assert_fails({"a": "text"}, [op])

    def test_cannot_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_rejects_non_json_document(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        for doc in [{1: "a"}, {"a": (1,)}, {"a": float("nan")}, object(), cyclic]:
            with self.subTest(doc=type(doc).__name__), self.assertRaises(JsonPatchError):
                apply_patch(doc, [])

    def test_invalid_patch_does_not_touch_document(self) -> None:
        self.assert_fails(
            {"a": 1},
            [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/b"}],
        )


if __name__ == "__main__":
    unittest.main()
