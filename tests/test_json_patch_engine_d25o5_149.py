import copy
import unittest

from repo_ready.json_patch_engine_d25o5_149 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": 7}], "": 1}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), 7)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class JsonPatchOperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": None})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/x", "path": "/y"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "y": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": False}, [{"op": "test", "path": "/n", "value": 0}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 3},
            {"op": "move", "from": "/m~0n", "path": "/x~1y"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 3, "x/y": 2})


class JsonPatchAtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_everything(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_input_document_and_patch_values_not_mutated(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(value, {"nested": [1]})


class JsonPatchErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, error=JsonPatchError) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}], JsonPointerError)
        for path in ("/a/2", "/a/-"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "remove", "path": path}], JsonPointerError)
                self.assertPatchFails(
                    doc, [{"op": "replace", "path": path, "value": 0}], JsonPointerError
                )

    def test_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}], JsonPointerError)
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            {"op": "add"},
            ["not an object"],
            [{"path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "copy", "path": "/b", "from": 3}],
            [{"op": "remove", "path": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)


if __name__ == "__main__":
    unittest.main()
