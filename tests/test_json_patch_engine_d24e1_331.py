import copy
import unittest

from repo_ready.json_patch_engine_d24e1_331 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_paths(self) -> None:
        doc = {"list": [1, 2], "num": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/num/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": [1, 3]}
        patch = [
            {"op": "add", "path": "/bar", "value": "baz"},
            {"op": "add", "path": "/foo/1", "value": 2},
            {"op": "add", "path": "/foo/-", "value": 4},
            {"op": "add", "path": "/foo/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"foo": [1, 2, 3, 4, 5], "bar": "baz"})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"x": None}},
            {"op": "replace", "path": "/b/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"x": None}, "b": [9, 2]})

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_keeps_booleans_distinct_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
            {"op": "add", "path": "/~0~1", "value": 3},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "~/": 3})

    def test_input_is_not_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": [1]}
        apply_patch(doc, [
            {"op": "add", "path": "/a/0", "value": value},
            {"op": "remove", "path": "/b/c"},
        ])
        self.assertEqual(doc, original)
        self.assertEqual(value, {"nested": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_everything(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_after_move_leaves_input_intact(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)


class EdgeErrorsTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for operation in (
            {"op": "add", "path": "/list/3", "value": 0},
            {"op": "add", "path": "/list/01", "value": 0},
            {"op": "add", "path": "/list/-1", "value": 0},
            {"op": "add", "path": "/list/x", "value": 0},
            {"op": "remove", "path": "/list/2"},
            {"op": "remove", "path": "/list/-"},
            {"op": "replace", "path": "/list/-", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "n": 1}
        for operation in (
            {"op": "add", "path": "/missing/x", "value": 0},
            {"op": "add", "path": "/n/x", "value": 0},
            {"op": "copy", "from": "/a", "path": "/missing/x"},
            {"op": "move", "from": "/a", "path": "/missing/x"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"op": "remove", "path": "/b"},
            {"op": "replace", "path": "/b", "value": 0},
            {"op": "move", "from": "/b", "path": "/c"},
            {"op": "copy", "from": "/b", "path": "/c"},
            {"op": "test", "path": "/b", "value": 1},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails({"a": {}}, {"op": "move", "from": "", "path": "/a"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "test", "path": "/a"},
            {"op": "add", "path": 5, "value": 1},
            {"op": "add", "path": "b", "value": 1},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_patch_must_be_list_of_objects(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "test", "path": "", "value": {}})
        with self.assertRaises(JsonPatchError):
            apply_patch({}, ["add"])


if __name__ == "__main__":
    unittest.main()
