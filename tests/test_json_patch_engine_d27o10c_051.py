import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_051 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTest(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/a~2", "/~a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationsTest(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/3", "value": 4},
                {"op": "add", "path": "/a/-", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/2"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/t", 1), ("/n", "1"), ("/a", [1])):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 3, "x/y": 2})


class AtomicityTest(unittest.TestCase):
    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/1/c", "value": value}])
        self.assertEqual(doc, snapshot)
        result["a"][1]["c"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})

    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "remove", "path": "/list/0"},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_add(self) -> None:
        doc = {"a": {}}
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/a/b", "value": 1},
                    {"op": "add", "path": "/missing/c", "value": 1},
                ],
            )
        self.assertEqual(doc, {"a": {}})


class EdgeErrorTest(unittest.TestCase):
    def assertPatchFails(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "test", "path": "/a/x", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b", "value": 0},
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 0},
            {"op": "move", "from": "/x", "path": "/y"},
            {"op": "copy", "from": "/x", "path": "/y"},
            {"op": "copy", "from": "/a", "path": "/x/y"},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assertPatchFails(doc, {"op": "move", "from": "", "path": "/a/x"})
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a", "value": 1},
            {"op": "merge", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": 1, "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assertPatchFails({}, operation)  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
