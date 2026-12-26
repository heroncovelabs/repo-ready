import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_076 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPatch(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 1)
        for bad in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPointerError):
                parse_pointer(bad)

    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [0]}]), [0])

    def test_remove_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move_copy(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": 2}, [{"op": "move", "from": "/a/x", "path": "/c"}]),
            {"a": {}, "b": 2, "c": 1},
        )
        doc = {"a": [1]}
        out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_test_op(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_atomic_rollback_and_no_mutation(self) -> None:
        doc = {"a": 1, "l": [1]}
        orig = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, orig)
        apply_patch(doc, patch[:2])
        self.assertEqual(doc, orig)

    def test_edge_errors(self) -> None:
        bad = [
            [{"op": "add", "path": "/q/b", "value": 1}],  # missing parent
            [{"op": "remove", "path": "/-"}],
            [{"op": "remove", "path": "/1"}],
            [{"op": "remove", "path": ""}],
            [{"op": "replace", "path": "/zz", "value": 1}],
            [{"op": "move", "from": "/a", "path": "/a/b"}],
            [{"op": "move", "from": "/nope", "path": "/c"}],
            [{"op": "copy", "path": "/c"}],
            [{"op": "add", "path": "/c"}],
            [{"op": "bogus", "path": "/c"}],
            [{"path": "/c"}],
            ["x"],
        ]
        for patch in bad:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": {}}, patch)
        for path in ("/5", "/01", "/x", "/-1", "/1e"):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch([0], [{"op": "add", "path": path, "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_move_to_self(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})


if __name__ == "__main__":
    unittest.main()
