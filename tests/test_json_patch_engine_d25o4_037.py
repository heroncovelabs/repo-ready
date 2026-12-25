import unittest

from repo_ready.json_patch_engine_d25o4_037 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer(""), [])
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 1)

    def test_invalid(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/-", "value": 2}]), {"a": [1, 2]})
        self.assertEqual(apply_patch({"a": [1]}, [{"op": "add", "path": "/a/0", "value": 0}]), {"a": [0, 1]})
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/1", "value": 9}]), {"a": [1, 9]})

    def test_move(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}]), {"b": 1})

    def test_copy_is_deep(self) -> None:
        out = apply_patch(
            {"a": [1]},
            [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}],
        )
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_test(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": 1}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])


class TestAtomic(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/l/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, {"a": 1, "l": [1]})

    def test_input_not_mutated(self) -> None:
        doc = {"a": {"b": 1}}
        apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}])
        self.assertEqual(doc, {"a": {"b": 1}})


class TestErrors(unittest.TestCase):
    def check(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_bad_indices(self) -> None:
        self.check([1], {"op": "add", "path": "/5", "value": 0})
        self.check([1], {"op": "add", "path": "/01", "value": 0})
        self.check([1], {"op": "add", "path": "/x", "value": 0})
        self.check([1], {"op": "add", "path": "/-1", "value": 0})
        self.check([1], {"op": "remove", "path": "/1"})
        self.check([1], {"op": "replace", "path": "/-", "value": 0})

    def test_missing_parent_and_target(self) -> None:
        self.check({}, {"op": "add", "path": "/a/b", "value": 1})
        self.check({}, {"op": "remove", "path": "/a"})
        self.check({}, {"op": "replace", "path": "/a", "value": 1})
        self.check({}, {"op": "copy", "from": "/a", "path": "/b"})

    def test_move_into_descendant(self) -> None:
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": "/a/b/c"})

    def test_malformed(self) -> None:
        self.check({}, {"op": "bogus", "path": ""})
        self.check({}, {"op": "add", "path": "/a"})
        self.check({}, {"op": "remove", "path": ""})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, "nope")


if __name__ == "__main__":
    unittest.main()
