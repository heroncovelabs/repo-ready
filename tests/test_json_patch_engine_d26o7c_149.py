import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_149 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        doc = {"a/b": {"m~n": 1}}
        self.assertEqual(resolve_pointer(doc, "/a~1b/m~0n"), 1)

    def test_invalid_pointers(self) -> None:
        for bad in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)

    def test_resolve_does_not_alias(self) -> None:
        doc = {"a": [1]}
        resolve_pointer(doc, "/a").append(2)
        self.assertEqual(doc, {"a": [1]})


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": 1}]), {"a": 1})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": 5}]), 5)

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "remove", "path": "/0"}]), [2])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 9}]), [1, 9])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": 2}, [{"op": "move", "from": "/a/b", "path": "/d"}]),
            {"a": {}, "c": 2, "d": 1},
        )
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]), [2, 3, 1])

    def test_copy(self) -> None:
        out = apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}])
        out["b"].append(2)
        self.assertEqual(out["a"], [1])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 3}])


class TestAtomicAndErrors(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "remove", "path": "/l/0"},
                    {"op": "test", "path": "/a", "value": 99},
                ],
            )
        self.assertEqual(doc, before)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}])
        self.assertEqual(doc, before)

    def test_edge_errors(self) -> None:
        cases = [
            ({"a": 1}, {"op": "remove", "path": "/b"}),
            ({"a": 1}, {"op": "replace", "path": "/b", "value": 1}),
            ({}, {"op": "add", "path": "/x/y", "value": 1}),
            ([1], {"op": "add", "path": "/3", "value": 1}),
            ([1], {"op": "add", "path": "/01", "value": 1}),
            ([1], {"op": "add", "path": "/x", "value": 1}),
            ([1], {"op": "remove", "path": "/1"}),
            ([1], {"op": "remove", "path": "/-"}),
            ([1], {"op": "remove", "path": "/-1"}),
            (1, {"op": "remove", "path": ""}),
            ({}, {"op": "bogus", "path": "/a"}),
            ({}, {"op": "add", "path": "/a"}),
            ({}, {"op": "move", "path": "/a"}),
            ({}, {"op": "add", "value": 1}),
            ({"a": 1}, {"op": "move", "from": "/zz", "path": "/b"}),
            ({"a": 1}, {"op": "add", "path": "a", "value": 1}),
        ]
        for doc, op in cases:
            with self.subTest(op=op), self.assertRaises(JsonPatchError):
                apply_patch(doc, [op])

    def test_move_into_descendant(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_to_self_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
