import copy
import unittest

from repo_ready.json_patch_engine_d25o6b_137 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_rejects_bad_traversal(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/n/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": 1}},
            ]),
            {"a": [1, 2, 3, 4], "b": {"c": 1}},
        )
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        result = apply_patch(doc, [
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/b"},
        ])
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch({"a": [1, 2], "b": 1}, [
            {"op": "replace", "path": "/a/1", "value": 9},
            {"op": "replace", "path": "/b", "value": None},
        ])
        self.assertEqual(result, {"a": [1, 9], "b": None})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch({"a": {"x": 1}, "list": [1, 2, 3]}, [
            {"op": "move", "from": "/a/x", "path": "/b"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ])
        self.assertEqual(result, {"a": {}, "b": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/x/-", "value": 2},
        ])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/a/0", 2), ("/t", 1), ("/n", True), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchTestFailed):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 3},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            ])
        self.assertEqual(doc, snapshot)

    def test_failed_operation_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [
                {"op": "replace", "path": "/a/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": {"b": 1}})


class TestEdgeErrors(unittest.TestCase):
    def assert_patch_error(self, doc, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
        ):
            with self.subTest(op=op):
                self.assert_patch_error(doc, [op], JsonPointerError)

    def test_add_at_end_index_appends(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2]}
        )

    def test_missing_parents(self) -> None:
        doc = {"a": 1}
        for op in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/y", "value": 0},
            {"op": "remove", "path": "/x"},
            {"op": "replace", "path": "/x", "value": 0},
            {"op": "copy", "from": "/x", "path": "/b"},
            {"op": "move", "from": "/x", "path": "/b"},
            {"op": "test", "path": "/x", "value": 0},
        ):
            with self.subTest(op=op):
                self.assert_patch_error(doc, [op], JsonPointerError)

    def test_cannot_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_patch_error(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_cannot_remove_root(self) -> None:
        self.assert_patch_error({}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assert_patch_error({}, patch)

    def test_error_reports_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchTestFailed, "operation 1"):
            apply_patch({"a": 1}, [
                {"op": "test", "path": "/a", "value": 1},
                {"op": "test", "path": "/a", "value": 2},
            ])


if __name__ == "__main__":
    unittest.main()
