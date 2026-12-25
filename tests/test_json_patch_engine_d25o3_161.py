import copy
import unittest

from repo_ready.json_patch_engine_d25o3_161 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_escapes(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/"), ["a/b", "m~n", ""])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", None):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_dicts_and_lists_without_mutation(self) -> None:
        document = {"a/b": [1, {"m~n": 2}], "": 3}
        snapshot = copy.deepcopy(document)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/m~0n"), 2)
        self.assertEqual(resolve_pointer(document, "/"), 3)
        self.assertIs(resolve_pointer(document, ""), document)
        self.assertEqual(document, snapshot)

    def test_resolve_errors(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(document, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        document = {"a": [1, 3]}
        result = apply_patch(
            document,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": 1}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(document, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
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
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/2"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        document = {"a": [1, {"b": True}], "c~d": None}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/c~0d", "value": None},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_keeps_booleans_distinct_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_values_are_copied_into_document(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_everything(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)
        self.assertEqual(document, snapshot)

    def test_failed_later_operation_leaves_input_untouched(self) -> None:
        document = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/x"}])
        self.assertEqual(document, {"a": {"b": 1}})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, document, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_invalid_array_indices(self) -> None:
        document = {"a": [1, 2]}
        for path, op in (
            ("/a/3", "add"),
            ("/a/01", "add"),
            ("/a/-1", "add"),
            ("/a/x", "add"),
            ("/a/2", "replace"),
            ("/a/-", "replace"),
            ("/a/2", "remove"),
            ("/a/-", "remove"),
        ):
            with self.subTest(path=path, op=op):
                self.assertPatchFails(document, [{"op": op, "path": path, "value": 0}])

    def test_missing_parents(self) -> None:
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assertPatchFails({"a": [1]}, [{"op": "add", "path": "/a/5/b", "value": 1}])

    def test_missing_targets(self) -> None:
        self.assertPatchFails({}, [{"op": "remove", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/b"}])
        self.assertPatchFails({}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/a"}])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_fails(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_patches(self) -> None:
        self.assertPatchFails({}, {"op": "add"})
        self.assertPatchFails({}, ["add"])
        self.assertPatchFails({}, [{"path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
