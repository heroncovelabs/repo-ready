import unittest

from repo_ready.json_patch_engine_d27o9a_037 import (
    JsonPatchError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve,
)


class TestPointer(unittest.TestCase):
    def test_escapes(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(escape_token("a/b~"), "a~1b~0")
        self.assertEqual(resolve({"a/b": {"m~n": 1}}, "/a~1b/m~0n"), 1)

    def test_invalid(self) -> None:
        for bad in ("a", "/a~2", "/a~"):
            with self.assertRaises(JsonPatchError):
                parse_pointer(bad)


class TestOps(unittest.TestCase):
    def test_add_remove_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        out = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 9},
                {"op": "add", "path": "/a/-", "value": 7},
                {"op": "replace", "path": "/b", "value": 2},
                {"op": "remove", "path": "/a/0"},
            ],
        )
        self.assertEqual(out, {"a": [9, 2, 7], "b": 2})
        self.assertEqual(doc, {"a": [1, 2], "b": 1})

    def test_move_copy_test(self) -> None:
        out = apply_patch(
            {"a": {"x": [1]}, "b": 0},
            [
                {"op": "copy", "from": "/a/x", "path": "/c"},
                {"op": "move", "from": "/b", "path": "/d"},
                {"op": "test", "path": "/c", "value": [1]},
            ],
        )
        self.assertEqual(out, {"a": {"x": [1]}, "c": [1], "d": 0})
        out["c"].append(2)
        self.assertEqual(out["a"]["x"], [1])

    def test_root_replace(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/b", "value": 2},
                    {"op": "test", "path": "/a", "value": 5},
                ],
            )
        self.assertEqual(doc, {"a": 1})

    def test_test_bool_vs_int(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        out = apply_patch({}, [{"op": "add", "path": "/a~1b~0", "value": 1}])
        self.assertEqual(out, {"a/b~": 1})


class TestErrors(unittest.TestCase):
    def _fail(self, doc, op) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [op])

    def test_edge_errors(self) -> None:
        self._fail([1], {"op": "add", "path": "/5", "value": 0})
        self._fail([1], {"op": "add", "path": "/01", "value": 0})
        self._fail([1], {"op": "add", "path": "/x", "value": 0})
        self._fail([1], {"op": "remove", "path": "/1"})
        self._fail([1], {"op": "remove", "path": "/-"})
        self._fail({}, {"op": "add", "path": "/a/b", "value": 0})
        self._fail({}, {"op": "remove", "path": "/a"})
        self._fail({}, {"op": "replace", "path": "/a", "value": 0})
        self._fail({}, {"op": "remove", "path": ""})
        self._fail({}, {"op": "bogus", "path": ""})
        self._fail({}, {"op": "add", "path": "/a"})
        self._fail({}, {"op": "move", "path": "/a"})
        self._fail({"a": 1}, {"op": "copy", "from": "/z", "path": "/b"})

    def test_move_into_descendant(self) -> None:
        self._fail({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})

    def test_move_same_path_ok(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]),
            {"a": 1},
        )

    def test_patch_not_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
