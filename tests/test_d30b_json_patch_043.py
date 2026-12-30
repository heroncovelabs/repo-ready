import copy
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_json_patch_043 import (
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
        self.assertEqual(parse_pointer("/a//b"), ("a", "", "b"))

    def test_unescapes_in_rfc_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ("a/b", "m~n"))
        self.assertEqual(parse_pointer("/~01"), ("~1",))

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "a/b", "/~", "/~2", "/a~", "/~/x", " /a", "#/a"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_trailing_newline_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~\n")
        self.assertEqual(parse_pointer("/a\n"), ("a\n",))

    def test_non_string_pointer(self) -> None:
        for bad in (None, 0, ["a"], b"/a"):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_pointer(bad)  # type: ignore[arg-type]


class TestParsePatch(unittest.TestCase):
    def test_empty_patch(self) -> None:
        self.assertEqual(parse_patch([]), ())

    def test_preserves_order_and_fields(self) -> None:
        ops = parse_patch(
            [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "remove", "path": "/a"},
                {"op": "add", "path": "/b", "value": None},
            ]
        )
        self.assertEqual([o.op for o in ops], ["test", "remove", "add"])
        self.assertEqual(ops[1], PatchOperation(op="remove", path="/a", tokens=("a",)))
        self.assertTrue(ops[2].has_value)
        self.assertIsNone(ops[2].value)
        self.assertFalse(ops[1].has_value)

    def test_operation_is_frozen(self) -> None:
        (op,) = parse_patch([{"op": "remove", "path": "/a"}])
        with self.assertRaises(FrozenInstanceError):
            op.path = "/b"  # type: ignore[misc]

    def test_value_is_copied(self) -> None:
        value = {"k": [1]}
        (op,) = parse_patch([{"op": "add", "path": "/x", "value": value}])
        value["k"].append(2)
        self.assertEqual(op.value, {"k": [1]})

    def test_patch_must_be_list(self) -> None:
        for bad in (None, "[]", b"[]", {"op": "add"}, 3):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_malformed_operations(self) -> None:
        cases = [
            "add",
            ["add", "/a"],
            {},
            {"path": "/a"},
            {"op": "move", "path": "/a", "from": "/b"},
            {"op": "copy", "path": "/a", "from": "/b"},
            {"op": "ADD", "path": "/a", "value": 1},
            {"op": None, "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": None, "value": 1},
            {"op": "add", "path": "/~2", "value": 1},
            {"op": "remove", "path": "/a", "value": 1},
            {"op": "add", "path": "/a", "value": 1, "from": "/b"},
            {"op": "remove", "path": ""},
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(JsonPatchError) as ctx:
                parse_patch([{"op": "test", "path": "", "value": {}}, raw])
            self.assertEqual(ctx.exception.index, 1)

    def test_non_json_values(self) -> None:
        bad_values = (
            float("nan"),
            float("inf"),
            -float("inf"),
            {1: "a"},
            (1, 2),
            {1, 2},
            object(),
            [float("nan")],
            {"a": {"b": b"x"}},
        )
        for bad in bad_values:
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError):
                parse_patch([{"op": "add", "path": "/a", "value": bad}])


class TestApplyPatch(unittest.TestCase):
    def test_empty_patch_returns_equal_copy(self) -> None:
        doc = {"a": [1, 2]}
        result = apply_patch(doc, [])
        self.assertEqual(result, doc)
        self.assertIsNot(result, doc)
        self.assertIsNot(result["a"], doc["a"])

    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}]), {"foo": "bar", "baz": "qux"})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_positions(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/1", "value": "qux"}]), {"foo": ["bar", "qux", "baz"]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/0", "value": "q"}])["foo"][0], "q")
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/2", "value": "q"}])["foo"], ["bar", "baz", "q"])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/-", "value": "q"}])["foo"], ["bar", "baz", "q"])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/0", "value": 1}]), [1])
        self.assertEqual(apply_patch([], [{"op": "add", "path": "/-", "value": 1}]), [1])

    def test_add_at_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_nested_container_value(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/child", "value": {"grand": [1, {"x": None}]}}])
        self.assertEqual(result, {"child": {"grand": [1, {"x": None}]}})

    def test_escaped_and_empty_keys(self) -> None:
        doc = {"a/b": 1, "m~n": 2, "": 3}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "replace", "path": "/m~0n", "value": 20},
            {"op": "replace", "path": "/", "value": 30},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "m~n": 20, "": 30})

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/2"}]), [1, 2])
        self.assertEqual(apply_patch([1], [{"op": "remove", "path": "/0"}]), [])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]), {"a": None})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": "x"}]), [1, "x"])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_test_success(self) -> None:
        doc = {"a": {"b": [1, 2.0, "s", None, True, {"k": False}]}}
        patch = [
            {"op": "test", "path": "", "value": copy.deepcopy(doc)},
            {"op": "test", "path": "/a/b/0", "value": 1.0},
            {"op": "test", "path": "/a/b/1", "value": 2},
            {"op": "test", "path": "/a/b/5", "value": {"k": False}},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failures_are_strict(self) -> None:
        cases = [
            ({"a": 1}, "/a", True),
            ({"a": True}, "/a", 1),
            ({"a": 0}, "/a", False),
            ({"a": None}, "/a", False),
            ({"a": "1"}, "/a", 1),
            ({"a": [1, 2]}, "/a", [2, 1]),
            ({"a": [1]}, "/a", [1, 1]),
            ({"a": {"x": 1}}, "/a", {"x": 1, "y": 2}),
            ({"a": [True]}, "/a", [1]),
            ({"a": 1}, "/b", 1),
        ]
        for doc, path, value in cases:
            with self.subTest(doc=doc, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_operations_run_in_order(self) -> None:
        patch = [
            {"op": "add", "path": "/list", "value": []},
            {"op": "add", "path": "/list/-", "value": "a"},
            {"op": "add", "path": "/list/-", "value": "b"},
            {"op": "add", "path": "/list/0", "value": "c"},
            {"op": "test", "path": "/list", "value": ["c", "a", "b"]},
            {"op": "remove", "path": "/list/1"},
        ]
        self.assertEqual(apply_patch({}, patch), {"list": ["c", "b"]})

    def test_inserted_values_are_independent(self) -> None:
        value = {"shared": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}, {"op": "add", "path": "/b", "value": value}])
        result["a"]["shared"].append(2)
        self.assertEqual(result["b"], {"shared": [1]})
        self.assertEqual(value, {"shared": [1]})

    def test_deterministic(self) -> None:
        doc = {"z": 1, "a": [3, 2, 1]}
        patch = [{"op": "add", "path": "/m", "value": {"y": 1, "b": 2}}, {"op": "remove", "path": "/a/0"}]
        first = apply_patch(doc, patch)
        second = apply_patch(doc, patch)
        self.assertEqual(first, second)
        self.assertEqual(list(first), list(second))
        self.assertEqual(list(first), ["z", "a", "m"])

    def test_path_errors(self) -> None:
        cases = [
            ({"a": 1}, {"op": "remove", "path": "/missing"}),
            ({"a": 1}, {"op": "replace", "path": "/missing", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/missing/child", "value": 1}),
            ({"a": 1}, {"op": "add", "path": "/a/child", "value": 1}),
            ({"a": "str"}, {"op": "add", "path": "/a/0", "value": 1}),
            ([1, 2], {"op": "add", "path": "/3", "value": 1}),
            ([1, 2], {"op": "remove", "path": "/2"}),
            ([1, 2], {"op": "replace", "path": "/2", "value": 1}),
            ([1, 2], {"op": "remove", "path": "/-"}),
            ([1, 2], {"op": "replace", "path": "/-", "value": 1}),
            ([1, 2], {"op": "test", "path": "/-", "value": 1}),
            ([1, 2], {"op": "add", "path": "/01", "value": 1}),
            ([1, 2], {"op": "add", "path": "/-1", "value": 1}),
            ([1, 2], {"op": "add", "path": "/+1", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1.0", "value": 1}),
            ([1, 2], {"op": "add", "path": "/ 1", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1 ", "value": 1}),
            ([1, 2], {"op": "add", "path": "/1\n", "value": 1}),
            ([1, 2], {"op": "add", "path": "/", "value": 1}),
            ([1, 2], {"op": "add", "path": "/١", "value": 1}),
            ([[1]], {"op": "add", "path": "/0/x", "value": 1}),
            (5, {"op": "add", "path": "/a", "value": 1}),
            (None, {"op": "remove", "path": "/a"}),
        ]
        for doc, op in cases:
            with self.subTest(doc=doc, op=op), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(doc, [op])
            self.assertEqual(ctx.exception.index, 0)

    def test_invalid_document(self) -> None:
        for bad in ({1: "a"}, (1,), {"a": float("nan")}, object()):
            with self.subTest(bad=bad), self.assertRaises(JsonPatchError) as ctx:
                apply_patch(bad, [])
            self.assertIsNone(ctx.exception.index)

    def test_error_is_value_error_with_index(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])
        self.assertIsInstance(ctx.exception, JsonPatchError)
        self.assertEqual(ctx.exception.index, 1)
        self.assertIn("operation 1", str(ctx.exception))


class TestAtomicRollback(unittest.TestCase):
    def test_failure_leaves_input_untouched(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 3)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(result, {"a": [1, 2]})
        self.assertEqual(doc, {"a": [1]})

    def test_invalid_later_operation_rejected_before_any_change(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "path": "/b", "from": "/a"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": 1})


if __name__ == "__main__":
    unittest.main()
