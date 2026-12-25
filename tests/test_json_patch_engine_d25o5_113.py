import copy
import unittest

from repo_ready.json_patch_engine_d25o5_113 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_escapes(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, before)

    def test_resolve_invalid_indices(self) -> None:
        doc = {"list": [1, 2]}
        for pointer in ("/list/2", "/list/01", "/list/-", "/list/-1", "/list/x", "/missing"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/new", "value": {"k": "v"}},
                {"op": "add", "path": "/a~1b", "value": True},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4], "new": {"k": "v"}, "a/b": True})
        self.assertEqual(doc, {"list": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/1", "value": 7}],
        )
        self.assertEqual(result, {"a": 9, "b": [1, 7]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "y": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/t", 1), ("/n", True), ("/a/0", 2)):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_values_are_copied_from_patch(self) -> None:
        value = {"k": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(1)
        self.assertEqual(value, {"k": []})


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1]}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, before)

    def test_rollback_after_failed_later_op(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, before)


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/list/3", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/list/01", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/list/-1", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/2"}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/-"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/list/2", "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assert_fails(doc, [{"op": "replace", "path": "/missing", "value": 0}])
        self.assert_fails(doc, [{"op": "copy", "from": "/missing", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "from": "/missing", "path": "/b"}])
        self.assert_fails(doc, [{"op": "test", "path": "/missing", "value": None}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_prefix_string(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "bogus", "path": "/a"}])
        self.assert_fails(doc, [{"path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "path": "/b"}])
        self.assert_fails(doc, [{"op": "remove", "path": "a"}])
        self.assert_fails(doc, [{"op": "remove", "path": ""}])
        self.assert_fails(doc, ["not-an-object"])
        self.assert_fails(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
