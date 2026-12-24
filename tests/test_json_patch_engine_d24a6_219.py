import copy
import unittest

from repo_ready.json_patch_engine_d24a6_219 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_and_empty_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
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

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/1", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "list": [1, 2, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "move", "from": "/a/x", "path": "/y"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "y": 1, "list": [2, 3, 1]})

    def test_move_to_sibling_with_shared_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/f", 1), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchTestFailed):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "add", "path": "/~1", "value": 2},
            ],
        )
        self.assertEqual(result, {"m~n": 1, "/": 2})


class TestAtomicity(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b/d", "value": value},
                                   {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, snapshot)
        result["b"]["d"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchTestFailed):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [{"op": "remove", "path": "/a"}, {"op": "add", "path": "/x/y", "value": 1}],
            )
        self.assertEqual(doc, {"a": 1})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, operation, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/list/3", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/list/01", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/list/-1", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/list/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/list/-"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/list/2", "value": 0}, JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "n": 5}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 1}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/n/y", "value": 1}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/c"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/c", "value": 1}, JsonPointerError)
        self.assert_fails(doc, {"op": "copy", "from": "/c", "path": "/d"}, JsonPointerError)
        self.assert_fails(doc, {"op": "move", "from": "/c", "path": "/d"}, JsonPointerError)
        self.assert_fails(doc, {"op": "test", "path": "/c", "value": 1}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a"})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "frobnicate", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "move", "path": "/b"})
        self.assert_fails(doc, {"op": "add", "path": 3, "value": 1})
        self.assert_fails(doc, "not an operation")  # type: ignore[arg-type]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})  # type: ignore[arg-type]

    def test_error_message_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])


if __name__ == "__main__":
    unittest.main()
