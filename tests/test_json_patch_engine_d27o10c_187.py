import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_187 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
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

    def test_escaped_keys_in_patch(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        out = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 9},
                {"op": "test", "path": "/m~0n", "value": 2},
            ],
        )
        self.assertEqual(out, {"a/b": 9, "m~n": 2})


class TestOps(unittest.TestCase):
    def test_add(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]), [1, 2, 3])
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch({"a": {"b": 1}, "c": 2}, [{"op": "move", "from": "/a/b", "path": "/d"}]),
            {"a": {}, "c": 2, "d": 1},
        )
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]), [2, 3, 1])

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        out["c"]["b"].append(2)
        self.assertEqual(out["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": 2}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": True}])


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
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
        doc = {"a": [1]}
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})

    def test_patch_value_not_aliased(self) -> None:
        val = {"x": 1}
        out = apply_patch({}, [{"op": "add", "path": "/a", "value": val}])
        out["a"]["x"] = 2
        self.assertEqual(val, {"x": 1})


class TestEdgeErrors(unittest.TestCase):
    def assertFails(self, doc, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_bad_indices(self) -> None:
        self.assertFails([1], [{"op": "add", "path": "/5", "value": 0}])
        self.assertFails([1], [{"op": "add", "path": "/01", "value": 0}])
        self.assertFails([1], [{"op": "add", "path": "/-1", "value": 0}])
        self.assertFails([1], [{"op": "add", "path": "/x", "value": 0}])
        self.assertFails([1], [{"op": "remove", "path": "/1"}])
        self.assertFails([1], [{"op": "remove", "path": "/-"}])
        self.assertFails([1], [{"op": "replace", "path": "/1", "value": 0}])

    def test_missing_parent_and_target(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertFails({}, [{"op": "remove", "path": "/a"}])
        self.assertFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertFails({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_move_into_descendant(self) -> None:
        self.assertFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_same_location_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_malformed_ops(self) -> None:
        self.assertFails({}, [{"op": "bogus", "path": "/a"}])
        self.assertFails({}, [{"op": "add", "path": "/a"}])
        self.assertFails({}, [{"op": "move", "path": "/a"}])
        self.assertFails({}, [{"op": "add", "value": 1}])
        self.assertFails({}, ["nope"])
        self.assertFails({}, {"op": "add"})
        self.assertFails({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
