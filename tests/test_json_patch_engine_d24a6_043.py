import copy
import unittest

from repo_ready.json_patch_engine_d24a6_043 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~2", "/a~", None):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)  # type: ignore[arg-type]

    def test_resolve_dicts_lists_and_escapes(self) -> None:
        doc = {"a/b": [1, {"m~n": 8}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "x"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/x~1y", "value": True},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": 1}, "x/y": True})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [
                {"op": "replace", "path": "/a/1", "value": 9},
                {"op": "replace", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [1, 9], "b": None})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": []}]), [])

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": [1], "v": {"k": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/0", "value": value}])
        self.assertEqual(doc, snapshot)
        result["a"][0]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/2", "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/nope", "path": "/c"}])
        self.assertPatchFails({"s": 1}, [{"op": "add", "path": "/s/x", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "add"})  # type: ignore[arg-type]
        self.assertPatchFails(doc, ["not an op"])
        self.assertPatchFails(doc, [{"op": "bogus", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "copy", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])
        self.assertPatchFails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
