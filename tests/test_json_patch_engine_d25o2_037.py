import copy
import unittest

from repo_ready.json_patch_engine_d25o2_037 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPatch(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch({"a": [1, 3]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])
        with self.assertRaises(JsonPointerError):
            apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": []}, [{"op": "move", "from": "/a/b", "path": "/c/0"}]),
            {"a": {}, "c": [1]},
        )

    def test_copy(self) -> None:
        out = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out["a"], out["b"])
        self.assertIsNot(out["a"], out["b"])

    def test_test_op(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), doc)
        with self.assertRaises(PatchTestError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": 2}])

    def test_atomic_rollback(self) -> None:
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(PatchTestError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/l/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, before)

    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        doc = {"a/b": 1, "m~n": 2, "~1": 3}
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 2)
        self.assertEqual(resolve_pointer(doc, "/~01"), 3)

    def test_input_not_mutated(self) -> None:
        doc = {"a": [1]}
        val = {"x": 1}
        out = apply_patch(doc, [{"op": "add", "path": "/b", "value": val}])
        out["b"]["x"] = 2
        self.assertEqual(val, {"x": 1})
        self.assertEqual(doc, {"a": [1]})

    def test_edge_errors(self) -> None:
        bad = [
            [{"op": "add", "path": "/a/b/c", "value": 1}],
            [{"op": "add", "path": "/l/5", "value": 1}],
            [{"op": "add", "path": "/l/01", "value": 1}],
            [{"op": "add", "path": "/l/x", "value": 1}],
            [{"op": "add", "path": "/l/-1", "value": 1}],
            [{"op": "remove", "path": "/l/1"}],
            [{"op": "remove", "path": "/zz"}],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "add", "path": "/a~2", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "bogus", "path": "/a"}],
            [{"op": "move", "from": "/d", "path": "/d/x"}],
            [{"op": "copy", "from": "/nope", "path": "/x"}],
            ["notadict"],
        ]
        for patch in bad:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"l": [1], "d": {}}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})

    def test_move_same_path(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})


if __name__ == "__main__":
    unittest.main()
