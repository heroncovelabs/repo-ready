import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_json_patch_023 import (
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

    def test_decodes_escapes_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ["a", "a/b", " /a", "/~", "/a~2", "/~a", "/a~"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        for pointer in [None, 1, ["a"], b"/a"]:
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_parses_operations_in_order(self) -> None:
        ops = parse_patch(
            [
                {"op": "add", "path": "/a", "value": 1},
                {"op": "remove", "path": "/b"},
                {"op": "replace", "path": "/c~1d", "value": None},
                {"op": "test", "path": "", "value": {}},
            ]
        )
        self.assertEqual([o.op for o in ops], ["add", "remove", "replace", "test"])
        self.assertEqual(ops[2].tokens, ("c/d",))
        self.assertIsNone(ops[2].value)
        self.assertEqual(ops[3].tokens, ())

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": 1}])
        self.assertIsInstance(op, PatchOperation)
        with self.assertRaises(FrozenInstanceError):
            op.op = "remove"  # type: ignore[misc]

    def test_value_is_copied_from_raw_patch(self) -> None:
        value = {"x": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/a", "value": value}])
        value["x"].append(2)
        self.assertEqual(op.value, {"x": [1]})

    def test_rejects_non_list_patch(self) -> None:
        for patch in [None, {}, {"op": "add"}, "[]", 3]:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                parse_patch(patch)  # type: ignore[arg-type]

    def test_rejects_malformed_operations(self) -> None:
        cases = [
            "add",
            None,
            ["op", "add"],
            {},
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "remove", "path": ""},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": "add ", "path": "/a", "value": 1},
            {"op": 1, "path": "/a", "value": 1},
            {"op": None, "path": "/a", "value": 1},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/a", "value": 1, "extra": True},
            {"op": "add", "path": "/a", "value": 1, 1: "x"},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": None}, raw])
            self.assertEqual(ctx.exception.index, 1)

    def test_rejects_non_json_values(self) -> None:
        values = [
            float("nan"),
            float("inf"),
            -float("inf"),
            (1, 2),
            {1: "a"},
            {"a": {1, 2}},
            [object()],
            b"bytes",
            {"a": [float("nan")]},
        ]
        for value in values:
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": value}])


class TestApplyAdd(unittest.TestCase):
    def test_adds_object_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]),
            {"a": 1, "b": 2},
        )

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": [2]}]),
            {"a": [2]},
        )

    def test_adds_empty_key(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/", "value": 1}]), {"": 1})

    def test_inserts_into_array_at_boundaries(self) -> None:
        doc = {"x": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/0", "value": 0}]), {"x": [0, 1, 2]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/1", "value": 9}]), {"x": [1, 9, 2]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/2", "value": 3}]), {"x": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/x/-", "value": 3}]), {"x": [1, 2, 3]}
        )

    def test_appends_to_empty_array(self) -> None:
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": "a"}]), ["a"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": "a"}]), ["a"])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_escaped_keys(self) -> None:
        self.assertEqual(
            apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}]), {"a/b~c": 1}
        )

    def test_rejects_bad_array_positions(self) -> None:
        for path in ["/x/3", "/x/-1", "/x/01", "/x/1.0", "/x/a", "/x/", "/x/ 1", "/x/１", "/x/--"]:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch({"x": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_rejects_missing_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_rejects_child_of_scalar(self) -> None:
        for doc in [{"a": 1}, {"a": "s"}, {"a": None}]:
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "add", "path": "/a/b", "value": 1}])


class TestApplyRemove(unittest.TestCase):
    def test_removes_member_and_element(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a"}]), {"b": [1, 2, 3]})
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/b/0"}]), {"a": 1, "b": [2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/b/2"}]), {"a": 1, "b": [1, 2]}
        )

    def test_rejects_missing_targets(self) -> None:
        doc = {"a": 1, "b": [1]}
        for path in ["/c", "/b/1", "/b/-", "/a/x", "/c/d"]:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "remove", "path": path}])

    def test_rejects_remove_from_empty_array(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch([], [{"op": "remove", "path": "/0"}])


class TestApplyReplace(unittest.TestCase):
    def test_replaces_member_keeping_order(self) -> None:
        result = apply_patch({"a": 1, "b": 2}, [{"op": "replace", "path": "/a", "value": 9}])
        self.assertEqual(list(result.items()), [("a", 9), ("b", 2)])

    def test_replaces_array_element(self) -> None:
        self.assertEqual(
            apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": {"k": None}}]),
            [1, {"k": None}],
        )

    def test_replaces_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_rejects_missing_targets(self) -> None:
        for path in ["/b", "/a/0", "/l/2", "/l/-"]:
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1, "l": [0, 1]}, [{"op": "replace", "path": path, "value": 0}])


class TestApplyTest(unittest.TestCase):
    def test_passes_on_equal_values(self) -> None:
        doc = {"a": {"b": [1, 2.0, "s", None, True]}}
        for path, value in [
            ("/a/b/0", 1),
            ("/a/b/0", 1.0),
            ("/a/b/1", 2),
            ("/a/b/4", True),
            ("/a/b/3", None),
            ("/a", {"b": [1, 2, "s", None, True]}),
            ("", copy.deepcopy(doc)),
        ]:
            with self.subTest(path=path, value=value):
                self.assertEqual(apply_patch(doc, [{"op": "test", "path": path, "value": value}]), doc)

    def test_fails_on_different_values(self) -> None:
        doc = {"a": [1, True, 0, "1", {"k": 1}, [1]]}
        for path, value in [
            ("/a/0", True),
            ("/a/1", 1),
            ("/a/2", False),
            ("/a/2", None),
            ("/a/3", 1),
            ("/a/4", {"k": 1, "j": 2}),
            ("/a/4", {"k": True}),
            ("/a/5", [1, 1]),
            ("/a/5", {"0": 1}),
            ("/missing", 1),
            ("/a/6", 1),
        ]:
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestApplyPatchAtomicity(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_scalar_documents(self) -> None:
        self.assertIsNone(apply_patch(None, []))
        self.assertEqual(apply_patch(0, [{"op": "test", "path": "", "value": 0}]), 0)

    def test_does_not_mutate_input_on_success(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
        self.assertEqual(doc, snapshot)

    def test_rolls_back_on_failure(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "add", "path": "/b/d", "value": 2},
            {"op": "test", "path": "/b/c", "value": 2},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_validates_whole_patch_before_applying(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "bogus", "path": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})

    def test_operations_apply_sequentially(self) -> None:
        patch = [
            {"op": "add", "path": "/l", "value": []},
            {"op": "add", "path": "/l/-", "value": "x"},
            {"op": "add", "path": "/l/0", "value": "w"},
            {"op": "test", "path": "/l", "value": ["w", "x"]},
            {"op": "replace", "path": "/l/1", "value": "y"},
            {"op": "remove", "path": "/l/0"},
        ]
        self.assertEqual(apply_patch({}, patch), {"l": ["y"]})

    def test_result_does_not_alias_patch_values(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_deterministic_results(self) -> None:
        patch = [{"op": "add", "path": "/z", "value": 1}, {"op": "add", "path": "/a", "value": 2}]
        first = apply_patch({"m": 0}, patch)
        second = apply_patch({"m": 0}, patch)
        self.assertEqual(list(first), ["m", "z", "a"])
        self.assertEqual(list(first.items()), list(second.items()))

    def test_rejects_non_json_document(self) -> None:
        for doc in [{"a": float("nan")}, {1: "a"}, (1,), {"a": object()}]:
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [])
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            apply_patch({}, [{"op": "remove", "path": "/a"}])


if __name__ == "__main__":
    unittest.main()
