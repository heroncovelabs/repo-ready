import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_088 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_parses_and_unescapes_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for bad in ("a", "/a~", "/a~2", 5):
            with self.subTest(bad=bad), self.assertRaises(JsonPointerError):
                parse_pointer(bad)  # type: ignore[arg-type]

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_bad_traversal(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for bad in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/n/0"):
            with self.subTest(bad=bad), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, bad)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": None}},
                {"op": "add", "path": "/x~1y", "value": "slash"},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": None}, "x/y": "slash"})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_to_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": 9},
                {"op": "replace", "path": "/b/0", "value": 0},
            ],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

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

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": True}
        self.assertEqual(
            apply_patch(
                doc,
                [
                    {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
                    {"op": "test", "path": "/n", "value": 1.0},
                ],
            ),
            doc,
        )
        for path, value in (("/n", True), ("/f", 1), ("/a/1", {"b": "y"}), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchTestFailed):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 3},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_any_failure_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}],
            )
        self.assertEqual(doc, snapshot)

    def test_added_values_are_not_shared_with_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestEdgeErrors(unittest.TestCase):
    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        bad_ops = [
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/x", "value": 0},
        ]
        for op in bad_ops:
            with self.subTest(op=op), self.assertRaises(JsonPointerError):
                apply_patch(doc, [op])

    def test_missing_parents(self) -> None:
        doc = {"a": 1}
        bad_ops = [
            {"op": "add", "path": "/missing/b", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "move", "from": "/a", "path": "/missing/b"},
        ]
        for op in bad_ops:
            with self.subTest(op=op), self.assertRaises(JsonPointerError):
                apply_patch(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        bad_patches = [
            "not a list",
            ["not an object"],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": 1, "value": 0}],
        ]
        for patch in bad_patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
