import copy
import unittest

from repo_ready.json_patch_engine_d25o4_161 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_escape_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"foo": ["bar"]}
        for pointer in ("/foo/01", "/foo/-", "/foo/1", "/foo/x", "/foo/-1"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        patch = [
            {"op": "add", "path": "/qux", "value": 1},
            {"op": "add", "path": "/foo/1", "value": "mid"},
            {"op": "add", "path": "/foo/-", "value": "end"},
            {"op": "add", "path": "/foo/4", "value": "last"},
        ]
        self.assertEqual(
            apply_patch(doc, patch),
            {"foo": ["bar", "mid", "baz", "end", "last"], "qux": 1},
        )

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"x": 1}},
            {"op": "replace", "path": "/b/1", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"x": 1}, "b": [1, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}, "arr": [1, 2, 3, 4]}
        patch = [
            {"op": "move", "from": "/foo/waldo", "path": "/qux/thud"},
            {"op": "move", "from": "/arr/1", "path": "/arr/3"},
        ]
        self.assertEqual(
            apply_patch(doc, patch),
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}, "arr": [1, 3, 4, 2]},
        )

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "c": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/c", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_operation_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])

    def test_value_is_copied_into_document(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class TestAtomicity(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        original = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 4}])
        self.assertEqual(doc, original)

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchTestFailed) as caught:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(caught.exception))
        self.assertEqual(doc, original)

    def test_failure_after_success_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, {"a": 1})


class TestErrors(unittest.TestCase):
    def test_missing_parent(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/missing/child", "value": 1}])

    def test_add_into_scalar_parent(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_invalid_array_indices_for_add(self) -> None:
        for path in ("/a/3", "/a/01", "/a/x"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"a": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_remove_and_replace_reject_append_index_and_missing_targets(self) -> None:
        for operation in (
            {"op": "remove", "path": "/a/-"},
            {"op": "remove", "path": "/a/2"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"a": [1, 2]}, [operation])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        for path in ("/a/b/c", "/a/c"):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "move", "from": "/a", "path": path}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_and_copy_missing_source(self) -> None:
        for op in ("move", "copy"):
            with self.subTest(op=op):
                with self.assertRaises(JsonPointerError):
                    apply_patch({"a": 1}, [{"op": op, "from": "/nope", "path": "/b"}])

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a", "value": 1},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "add", "path": 3, "value": 1},
            "add",
        ):
            with self.subTest(operation=operation):
                with self.assertRaises(JsonPatchError):
                    apply_patch({}, [operation])

    def test_patch_must_be_a_sequence(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
