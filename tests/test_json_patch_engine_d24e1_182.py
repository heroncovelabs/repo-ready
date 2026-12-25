import copy
import unittest

from repo_ready.json_patch_engine_d24e1_182 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPatch(unittest.TestCase):
    def test_add(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove_replace(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]), [9, 2])
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "replace", "path": "/x", "value": 1}])

    def test_move_copy(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]), {"a": [1], "b": [1]})

    def test_test_op_and_rollback(self):
        doc = {"a": 1}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "test", "path": "/a", "value": 2},
            ])
        self.assertEqual(doc, orig)
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), doc)

    def test_no_mutation(self):
        doc = {"a": {"b": [1]}}
        orig = copy.deepcopy(doc)
        out = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, orig)
        self.assertEqual(out["a"]["b"], [1, 2])

    def test_escaping(self):
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(resolve_pointer({"a/b": {"m~n": 3}}, "/a~1b/m~0n"), 3)
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~2")
        with self.assertRaises(JsonPatchError):
            parse_pointer("/a~")
        with self.assertRaises(JsonPatchError):
            parse_pointer("a")

    def test_edge_errors(self):
        bad = [
            [{"op": "add", "path": "/5", "value": 1}],
            [{"op": "add", "path": "/01", "value": 1}],
            [{"op": "add", "path": "/-1", "value": 1}],
            [{"op": "add", "path": "/x/y", "value": 1}],
            [{"op": "remove", "path": "/-"}],
            [{"op": "bogus", "path": ""}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            ["nope"],
        ]
        for p in bad:
            with self.assertRaises(JsonPatchError, msg=str(p)):
                apply_patch([1], p) if p[0] != {"op": "add", "path": "/x/y", "value": 1} else apply_patch({}, p)

    def test_move_into_descendant(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/c"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_patch_not_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
