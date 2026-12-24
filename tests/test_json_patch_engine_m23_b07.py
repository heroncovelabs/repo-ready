import copy
import unittest

from repo_ready.json_patch_engine_m23_b07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])

    def test_invalid(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)

    def test_resolve(self) -> None:
        d = {"a/b": [1, {"m~n": 5}]}
        self.assertEqual(resolve(d, "/a~1b/1/m~0n"), 5)


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "add", "path": "/1", "value": 9}]), [1, 9, 2])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [3]}]), [3])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 7}]), [7, 2])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": 2}, [{"op": "move", "from": "/a/b", "path": "/d"}]),
            {"a": {}, "c": 2, "d": 1},
        )

    def test_copy_is_deep(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/-", "value": 2}])
        self.assertEqual(out, {"a": [1], "b": [1, 2]})

    def test_test_op(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}]), {"a": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])


class TestAtomicAndErrors(unittest.TestCase):
    def test_rollback_and_no_mutation(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 3},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            ])
        self.assertEqual(doc, orig)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})

    def test_bad_patches(self) -> None:
        bad = [
            {"op": "add", "path": "/a/b/c", "value": 1},  # missing parent
            {"op": "add", "path": "/a/5", "value": 1},  # out of range
            {"op": "add", "path": "/a/01", "value": 1},  # leading zero
            {"op": "add", "path": "/a/x", "value": 1},
            {"op": "add", "path": "/a/-1", "value": 1},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "remove", "path": "/zz"},
            {"op": "remove", "path": ""},
            {"op": "replace", "path": "/zz", "value": 1},
            {"op": "replace", "path": "/a"},
            {"op": "move", "from": "/a", "path": "/a/0"},
            {"op": "move", "from": "/zz", "path": "/b"},
            {"op": "move", "path": "/b"},
            {"op": "copy", "from": "/zz", "path": "/b"},
            {"op": "bogus", "path": "/a"},
            {"op": "add", "value": 1},
            "nope",
        ]
        for op in bad:
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": [1, 2]}, [op])

    def test_patch_not_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
