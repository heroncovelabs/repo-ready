import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_176 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        doc = {"a": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_invalid_traversal(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": {"b": [1, 3]}}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/c", "value": "x"},
                {"op": "add", "path": "/a/b/1", "value": 2},
                {"op": "add", "path": "/a/b/-", "value": 4},
                {"op": "add", "path": "/a/b/0", "value": 0},
            ],
        )
        self.assertEqual(result, {"a": {"b": [0, 1, 2, 3, 4], "c": "x"}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_at_end_index(self) -> None:
        result = apply_patch([1], [{"op": "add", "path": "/1", "value": 2}])
        self.assertEqual(result, [1, 2])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": {"x": 1}}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_to_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/f", 1), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": value}, {"op": "remove", "path": "/b/c"}])
        self.assertEqual(doc, original)
        result["a"][-1]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_rollback_after_failed_add(self) -> None:
        doc = {"a": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}, {"op": "add", "path": "/x/y", "value": 1}])
        self.assertEqual(doc, {"a": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            for path in ("/list/2", "/list/-"):
                with self.subTest(op=op, path=path):
                    self.assertPatchFails(doc, [{"op": op, "path": path, "value": 0}])

    def test_missing_parents(self) -> None:
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({}, [{"op": "copy", "from": "/x", "path": "/y"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "/a", "path": "/b/c"}])

    def test_missing_targets(self) -> None:
        self.assertPatchFails({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/a"}])
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/x"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not-an-object"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({}, patch)
        self.assertPatchFails({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
