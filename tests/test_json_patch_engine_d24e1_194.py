import copy
import unittest

from repo_ready.json_patch_engine_d24e1_194 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ``~01`` is ``~0`` followed by ``1``, never ``~1``.
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": {}}]), {"a": [1, 3], "b": {}}
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": 9}]), 9)

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]),
            {"a": [1, 3]},
        )

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        self.assertEqual(
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/1", "value": 5},
                    {"op": "replace", "path": "/b", "value": "y"},
                ],
            ),
            {"a": [1, 5], "b": "y"},
        )
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": []}]), [])

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/c"}]),
            {"a": {}, "c": 1, "list": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/2"}]),
            {"a": {"b": 1}, "list": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": {"x": 1, "y": [True, None]}, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": {"y": [True, None], "x": 1.0}},
            {"op": "test", "path": "/n", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (True, "1", [1], 2):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "test", "path": "/a~1b", "value": 1},
            {"op": "move", "from": "/m~0n", "path": "/x~1y"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 1, "x/y": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/1/c", "value": value}])
        self.assertEqual(doc, snapshot)
        result["a"][1]["c"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_later_operation(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/a"}],
            )
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x", "/list/1.0", "/list/١"):
            self.assertPatchFails(doc, {"op": "add", "path": path, "value": 0})
        for op in ("remove", "replace", "test"):
            for path in ("/list/2", "/list/-"):
                self.assertPatchFails(doc, {"op": op, "path": path, "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        self.assertPatchFails(doc, {"op": "add", "path": "/missing/x", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/s/x", "value": 0})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/c"})
        self.assertPatchFails(doc, {"op": "remove", "path": ""})
        self.assertPatchFails(doc, {"op": "replace", "path": "/a/c", "value": 0})
        self.assertPatchFails(doc, {"op": "test", "path": "/a/c", "value": 0})
        self.assertPatchFails(doc, {"op": "move", "from": "/nope", "path": "/x"})
        self.assertPatchFails(doc, {"op": "move", "from": "/nope", "path": "/nope"})
        self.assertPatchFails(doc, {"op": "copy", "from": "/nope", "path": "/x"})
        self.assertPatchFails(doc, {"op": "copy", "from": "/a", "path": "/missing/x"})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a"})
        # A sibling sharing a string prefix is not a descendant.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "frobnicate", "path": "/a"})
        self.assertPatchFails(doc, {"path": "/a"})
        self.assertPatchFails(doc, {"op": "add", "path": "/b"})
        self.assertPatchFails(doc, {"op": "move", "path": "/b"})
        self.assertPatchFails(doc, {"op": "remove"})
        self.assertPatchFails(doc, {"op": "add", "path": "b", "value": 0})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ["not an operation"])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
