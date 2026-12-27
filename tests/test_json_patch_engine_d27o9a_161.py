import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_161 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/n/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": {"c": 1}}]),
            {"a": [1, 3], "b": {"c": 1}},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]),
            {"a": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]),
            {"a": [1, 3, 4]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]),
            {"a": [1, 3, 4]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a"}]), {"b": [1, 2, 3]})
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/b/1"}]), {"a": 1, "b": [1, 3]}
        )

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a", "value": 9}]),
            {"a": 9, "b": [1, 2]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/b/0", "value": 9}]),
            {"a": 1, "b": [9, 2]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/y"}]),
            {"a": {}, "b": [1, 2, 3], "y": 1},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/b/0", "path": "/b/2"}]),
            {"a": {"x": 1}, "b": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (True, "1", 2):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])


class AtomicityTestCase(unittest.TestCase):
    def test_input_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        value = {"k": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(doc, snapshot)
        result["a"][2]["k"].append(2)
        self.assertEqual(value, {"k": [1]})

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "b": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_remove(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/a/b"}],
            )
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, {"op": "add", "path": "/a/3", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/01", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/-1", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/a/x", "value": 0})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/2"})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/-"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/a/2", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assertPatchFails(doc, {"op": "add", "path": "/x/y", "value": 0})
        self.assertPatchFails(doc, {"op": "add", "path": "/s/y", "value": 0})
        self.assertPatchFails(doc, {"op": "remove", "path": "/a/missing"})
        self.assertPatchFails(doc, {"op": "replace", "path": "/missing", "value": 0})
        self.assertPatchFails(doc, {"op": "copy", "from": "/missing", "path": "/b"})
        self.assertPatchFails(doc, {"op": "move", "from": "/missing", "path": "/b"})
        self.assertPatchFails(doc, {"op": "test", "path": "/missing", "value": None})
        self.assertPatchFails(doc, {"op": "remove", "path": ""})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a"})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, {"op": "bogus", "path": "/a"})
        self.assertPatchFails({}, {"path": "/a"})
        self.assertPatchFails({}, {"op": "add", "value": 1})
        self.assertPatchFails({}, {"op": "add", "path": "/a"})
        self.assertPatchFails({"a": 1}, {"op": "move", "path": "/b"})
        self.assertPatchFails({}, {"op": "add", "path": "a", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["not an object"])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "test", "path": "", "value": {}})


if __name__ == "__main__":
    unittest.main()
