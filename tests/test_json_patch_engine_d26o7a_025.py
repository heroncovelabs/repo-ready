import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_025 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_escape_token_round_trips(self) -> None:
        token = "a/~b"
        self.assertEqual(escape_token(token), "a~1~0b")
        self.assertEqual(parse_pointer("/" + escape_token(token)), [token])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        document = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(document, ""), document)
        self.assertEqual(resolve_pointer(document, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(document, "/"), 0)
        self.assertEqual(resolve_pointer(document, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(document, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(document, "/ "), 7)

    def test_resolve_errors(self) -> None:
        document = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/scalar/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        result = apply_patch(
            {"a": [1, 3]},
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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/c", "path": "/c"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        document = {"a": [1, {"b": "x"}], "n": 1, "f": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
        ]
        self.assertEqual(apply_patch(document, patch), document)
        for path, value in (("/n", True), ("/f", 1), ("/n", "1"), ("/a", [1])):
            with self.subTest(path=path, value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class TestAtomicity(unittest.TestCase):
    def test_does_not_mutate_input_or_patch_values(self) -> None:
        document = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(document)
        value = {"nested": [1]}
        result = apply_patch(document, [{"op": "add", "path": "/d", "value": value}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(document, original)
        result["d"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_rollback_after_failed_test_op(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(document, patch)
        self.assertEqual(document, original)

    def test_rollback_after_failed_pointer(self) -> None:
        document = {"a": {"b": 1}}
        original = copy.deepcopy(document)
        with self.assertRaises(JsonPatchError):
            apply_patch(document, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(document, original)


class TestEdgeErrors(unittest.TestCase):
    def assertPatchFails(self, document, patch) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(document, patch)

    def test_invalid_array_indices(self) -> None:
        document = {"list": [1, 2]}
        for path, op in (
            ("/list/3", "add"),
            ("/list/-1", "add"),
            ("/list/01", "add"),
            ("/list/x", "add"),
            ("/list/2", "replace"),
            ("/list/-", "replace"),
            ("/list/2", "remove"),
            ("/list/-", "remove"),
        ):
            with self.subTest(path=path, op=op):
                self.assertPatchFails(document, [{"op": op, "path": path, "value": 0}])

    def test_missing_parents(self) -> None:
        document = {"a": {}, "s": 1}
        self.assertPatchFails(document, [{"op": "add", "path": "/missing/child", "value": 1}])
        self.assertPatchFails(document, [{"op": "add", "path": "/s/child", "value": 1}])
        self.assertPatchFails(document, [{"op": "copy", "from": "/a", "path": "/x/y"}])
        self.assertPatchFails(document, [{"op": "remove", "path": "/a/missing"}])
        self.assertPatchFails(document, [{"op": "replace", "path": "/a/missing", "value": 1}])
        self.assertPatchFails(document, [{"op": "move", "from": "/missing", "path": "/b"}])
        self.assertPatchFails(document, [{"op": "copy", "from": "/missing", "path": "/b"}])

    def test_move_into_own_descendant(self) -> None:
        document = {"a": {"b": {}}}
        original = copy.deepcopy(document)
        self.assertPatchFails(document, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(document, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(document, original)
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["not an object"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "copy", "path": "/a", "from": 3}],
            [{"op": "add", "path": "a", "value": 1}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
