import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_161 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_and_escapes(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_dicts_and_lists_without_mutation(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        before = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, before)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class JsonPatchOperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": True}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": True}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3], "b": 1},
            [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [{"op": "replace", "path": "/a/1", "value": 9}, {"op": "replace", "path": "/b", "value": None}],
        )
        self.assertEqual(result, {"a": [1, 9], "b": None})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"x": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/x", "path": "/b"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "b": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1}
        ok = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, ok), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])

    def test_added_values_do_not_alias_patch(self) -> None:
        value = {"x": []}
        patch = [{"op": "add", "path": "/v", "value": value}, {"op": "add", "path": "/v/x/-", "value": 1}]
        apply_patch({}, patch)
        self.assertEqual(value, {"x": []})


class JsonPatchAtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_everything(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failed_move_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "move", "from": "/a", "path": "/b"}])
        self.assertEqual(doc, {"a": 1})


class JsonPatchEdgeErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "add", "path": "/a/-1", "value": 0}],
            [{"op": "remove", "path": "/a/2"}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "replace", "path": "/a/x", "value": 0}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_missing_parents_and_members(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for patch in (
            [{"op": "add", "path": "/missing/child", "value": 0}],
            [{"op": "add", "path": "/s/x", "value": 0}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/a/missing", "value": 0}],
            [{"op": "copy", "from": "/missing", "path": "/c"}],
            [{"op": "test", "path": "/missing", "value": None}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            ["not an object"],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
