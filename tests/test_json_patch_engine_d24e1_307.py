import copy
import unittest

from repo_ready.json_patch_engine_d24e1_307 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": "x"}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/b/c", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 2}})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": 7}]), 7)

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "replace", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": None})
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1]
        )

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/n", "1"), ("/a/1", {})):
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_input_and_patch_values_not_mutated(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"x": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/v", "value": value}])
        result["a"]["v"]["x"].append(2)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/a/x", "value": 0}])

    def test_missing_targets_and_parents(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        self.assert_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/s/y", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/missing"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/missing", "value": 0}])
        self.assert_fails(doc, [{"op": "copy", "from": "/missing", "path": "/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "/missing", "path": "/c"}])
        self.assert_fails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a"}])
        # A sibling sharing a string prefix is not a descendant.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add"})  # type: ignore[arg-type]
        self.assert_fails(doc, ["add"])
        self.assert_fails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "remove"}])
        self.assert_fails(doc, [{"op": "remove", "path": 1}])
        self.assert_fails(doc, [{"op": "copy", "path": "/b"}])
        self.assert_fails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
