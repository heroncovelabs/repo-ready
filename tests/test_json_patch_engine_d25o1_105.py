import copy
import unittest

from repo_ready.json_patch_engine_d25o1_105 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~~0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3], "o": {}}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/o/k", "value": {"x": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "o": {"k": {"x": None}}})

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
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": True}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (True, 2, "1"):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "test", "path": "/a~1b", "value": 1},
                {"op": "replace", "path": "/m~0n", "value": 3},
                {"op": "add", "path": "/~01", "value": 4},
            ],
        )
        self.assertEqual(result, {"a/b": 1, "m~n": 3, "~1": 4})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input_or_alias_patch(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"v": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        self.assertEqual(doc, {"a": {"b": 1}})
        result["a"]["c"]["v"].append(2)
        self.assertEqual(value, {"v": [1]})


class ErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/01", "/a/-1", "/a/x", "/a/1.0", "/a/2", "/a/-"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "replace", "path": path, "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/s/0", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/missing"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/missing", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/missing", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/missing", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/a/b/c", "value": 1}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_missing_parent_rolls_back(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "/a", "path": "/x/y"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "b", "value": 1}])
        self.assertPatchFails(doc, ["add"])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])
        self.assertPatchFails(doc, {"op": "test", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
