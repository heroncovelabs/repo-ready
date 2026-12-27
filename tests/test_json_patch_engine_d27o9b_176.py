import copy
import unittest

from repo_ready.json_patch_engine_d27o9b_176 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [10, {"m~n": True}], "": 1}
        snapshot = copy.deepcopy(doc)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), True)
        self.assertEqual(resolve_pointer(doc, "/"), 1)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": None},
            ]),
            {"a": [1, 2, 3, 4, 5], "b": None},
        )
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": {"b": 1, "c": 2}, "l": [1, 2, 3]}
        result = apply_patch(doc, [
            {"op": "remove", "path": "/a/b"},
            {"op": "remove", "path": "/l/0"},
        ])
        self.assertEqual(result, {"a": {"c": 2}, "l": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch({"a": 1, "l": [1, 2]}, [
            {"op": "replace", "path": "/a", "value": {"x": 1}},
            {"op": "replace", "path": "/l/1", "value": 9},
        ])
        self.assertEqual(result, {"a": {"x": 1}, "l": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch({"a": {"b": 1}, "l": [1, 2, 3]}, [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/l/0", "path": "/l/-"},
        ])
        self.assertEqual(result, {"a": {}, "c": 1, "l": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 2},
        ])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1.0, {"b": "x"}]},
            {"op": "test", "path": "/a~1b", "value": 0},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(apply_patch(doc, patch[:1]), doc)
        for path, value in (("/n", True), ("/f", 0), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch({"a/b": 1, "m~n": 2}, [
            {"op": "replace", "path": "/a~1b", "value": 3},
            {"op": "remove", "path": "/m~0n"},
            {"op": "add", "path": "/~0~1", "value": 4},
        ])
        self.assertEqual(result, {"a/b": 3, "~/": 4})

    def test_value_is_not_shared_with_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, [
                {"op": "add", "path": "/a/-", "value": 3},
                {"op": "remove", "path": "/b/c"},
                {"op": "test", "path": "/a/0", "value": 99},
            ])
        self.assertEqual(doc, snapshot)

    def test_failure_after_move_rolls_back(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "move", "from": "/a", "path": "/z"},
                {"op": "remove", "path": "/a"},
            ])
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/l/3", "value": 0}],
            [{"op": "add", "path": "/l/01", "value": 0}],
            [{"op": "add", "path": "/l/-1", "value": 0}],
            [{"op": "add", "path": "/l/1.0", "value": 0}],
            [{"op": "remove", "path": "/l/2"}],
            [{"op": "remove", "path": "/l/-"}],
            [{"op": "replace", "path": "/l/-", "value": 0}],
            [{"op": "copy", "from": "/l/5", "path": "/x"}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for patch in (
            [{"op": "add", "path": "/missing/x", "value": 0}],
            [{"op": "add", "path": "/s/x", "value": 0}],
            [{"op": "add", "path": "/a/b/c", "value": 0}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/missing", "value": 0}],
            [{"op": "move", "from": "/missing", "path": "/x"}],
            [{"op": "test", "path": "/missing", "value": None}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_prefix_string(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["not an object"],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "copy", "path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": ["add"], "path": "/a", "value": 1}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
