import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_125 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("foo", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)

    def test_rejects_bad_traversal(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_member_and_array_elements(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(doc, {"a": [1, 3]})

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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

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
        doc = {"a": ["x", {"b": 1}], "flag": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": ["x", {"b": 1}]},
            {"op": "test", "path": "/flag", "value": True},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for value in (False, 1, "1"):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch({"flag": True}, [{"op": "test", "path": "/flag", "value": value}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "move", "from": "/a~1b", "path": "/c~0d"},
                {"op": "replace", "path": "/m~0n", "value": 3},
            ],
        )
        self.assertEqual(result, {"c~d": 1, "m~n": 3})

    def test_values_are_copied_from_the_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_everything(self) -> None:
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

    def test_caller_document_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}, {"op": "remove", "path": "/a"}])
        self.assertEqual(doc, snapshot)


class ErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for index in ("3", "01", "-1", "x", "1.0"):
            with self.subTest(index=index):
                self.assertPatchFails(doc, [{"op": "add", "path": f"/a/{index}", "value": 0}])
        for op in ({"op": "remove", "path": "/a/2"}, {"op": "replace", "path": "/a/-", "value": 0}):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for op in (
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/s/y", "value": 1},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "move", "from": "/missing", "path": "/c"},
            {"op": "copy", "from": "/a/b", "path": "/x/y"},
            {"op": "test", "path": "/missing", "value": None},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for op in (
            "add",
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "/b"},
            {"op": "move", "path": "/b"},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
        ):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
