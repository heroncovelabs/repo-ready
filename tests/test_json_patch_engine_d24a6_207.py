import copy
import unittest

from repo_ready.json_patch_engine_d24a6_207 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve,
)


def op(name, path, **kw):
    d = {"op": name, "path": path}
    d.update(kw)
    return d


class TestPointer(unittest.TestCase):
    def test_escaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid(self) -> None:
        for p in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(p)

    def test_resolve_copy(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        v = resolve(doc, "/a/1")
        v["b"] = 9
        self.assertEqual(doc["a"][1]["b"], 2)


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("add", "/b", value=2)]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [op("add", "/1", value=2)]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [op("add", "/-", value=2)]), [1, 2])
        self.assertEqual(apply_patch({}, [op("add", "", value=[1])]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [op("remove", "/a")]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [op("remove", "/0")]), [2, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "/a", value=5)]), {"a": 5})
        self.assertEqual(apply_patch([1, 2], [op("replace", "/1", value=9)]), [1, 9])
        self.assertEqual(apply_patch({"a": 1}, [op("replace", "", value=3)]), 3)

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": 2}, [op("move", "/d", **{"from": "/a/b"})]),
            {"a": {}, "c": 2, "d": 1},
        )
        self.assertEqual(apply_patch([1, 2, 3], [op("move", "/2", **{"from": "/0"})]), [2, 3, 1])

    def test_copy(self) -> None:
        out = apply_patch(
            {"a": {"x": 1}},
            [op("copy", "/b", **{"from": "/a"}), op("add", "/b/y", value=2)],
        )
        self.assertEqual(out, {"a": {"x": 1}, "b": {"x": 1, "y": 2}})

    def test_test(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [op("test", "/a", value=[1, 2])]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op("test", "/a", value=[1, 3])])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [op("test", "/a", value=True)])

    def test_escaped_paths(self) -> None:
        out = apply_patch({}, [op("add", "/a~1b", value=1), op("add", "/m~0n", value=2)])
        self.assertEqual(out, {"a/b": 1, "m~n": 2})


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                op("add", "/b", value=2),
                op("remove", "/a"),
                op("test", "/a", value=1),
            ])
        self.assertEqual(doc, orig)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        orig = copy.deepcopy(doc)
        val = {"k": [1]}
        out = apply_patch(doc, [op("add", "/c", value=val)])
        out["c"]["k"].append(2)
        self.assertEqual(doc, orig)
        self.assertEqual(val, {"k": [1]})


class TestErrors(unittest.TestCase):
    def fails(self, doc, patch) -> None:
        orig = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, orig)

    def test_bad_indices(self) -> None:
        self.fails([1], [op("add", "/5", value=0)])
        self.fails([1], [op("add", "/01", value=0)])
        self.fails([1], [op("add", "/-1", value=0)])
        self.fails([1], [op("add", "/x", value=0)])
        self.fails([1], [op("remove", "/1")])
        self.fails([1], [op("remove", "/-")])
        self.fails([1], [op("replace", "/1", value=0)])

    def test_missing_parent_and_target(self) -> None:
        self.fails({}, [op("add", "/a/b", value=1)])
        self.fails({}, [op("remove", "/a")])
        self.fails({}, [op("replace", "/a", value=1)])
        self.fails({"a": 1}, [op("add", "/a/b", value=1)])
        self.fails({}, [op("copy", "/y", **{"from": "/x"})])

    def test_move_into_descendant(self) -> None:
        self.fails({"a": {"b": 1}}, [op("move", "/a/c", **{"from": "/a"})])

    def test_move_same_path_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [op("move", "/a", **{"from": "/a"})]), {"a": 1})

    def test_malformed(self) -> None:
        self.fails({}, [op("bogus", "/a")])
        self.fails({}, [{"path": "/a"}])
        self.fails({}, [op("add", "/a")])
        self.fails({}, [op("move", "/a")])
        self.fails({}, ["nope"])
        self.fails({}, [op("remove", "")])
        self.fails({}, [op("add", "a", value=1)])


if __name__ == "__main__":
    unittest.main()
