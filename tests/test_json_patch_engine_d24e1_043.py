import copy
import unittest

from repo_ready.json_patch_engine_d24e1_043 import JsonPatchError, apply_patch, parse_pointer


class ParsePointerTest(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)


class OperationTest(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3], "b": {}}
        patch = [
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/b/c", "value": {"d": 1}},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4], "b": {"c": {"d": 1}}})

    def test_add_at_end_index_and_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/0"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [2, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        patch = [{"op": "replace", "path": "/a/1", "value": 5}, {"op": "replace", "path": "/b", "value": None}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 5], "b": None})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": 2.0}], "t": True}
        patch = [{"op": "test", "path": "/a", "value": [1, {"b": 2}]}, {"op": "test", "path": "/t", "value": True}]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "x/y~z": 2})


class AtomicityTest(unittest.TestCase):
    def test_failed_test_rolls_back(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_input_and_patch_not_mutated(self) -> None:
        doc = {"a": {"b": [1]}}
        value = {"v": [1]}
        patch = [{"op": "add", "path": "/a/c", "value": value}]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": [1]}})
        result["a"]["c"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})


class EdgeErrorTest(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/ 1"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for path in ("/a/2", "/a/-"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "replace", "path": path, "value": 0}])
                self.assertPatchFails(doc, [{"op": "remove", "path": path}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/missing"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/missing", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/missing", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/missing", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_string(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "remove", "path": "/a"})
        self.assertPatchFails(doc, ["remove"])
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "a"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
