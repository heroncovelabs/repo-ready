import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_049 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_rfc_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/01", "/foo/-", "/n/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": "x"},
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4], "bar": "x"})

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
                {"op": "replace", "path": "/a", "value": {"x": 1}},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
        )

    def test_move_array_element(self) -> None:
        result = apply_patch(
            {"foo": ["all", "grass", "cows", "eat"]},
            [{"op": "move", "from": "/foo/1", "path": "/foo/3"}],
        )
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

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
        doc = {"a": {"b": [1, "c"]}, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": {"b": [1, "c"]}},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": value},
                {"op": "remove", "path": "/b/c"},
            ],
        )
        self.assertEqual(doc, snapshot)
        result["a"][-1]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestAtomicityAndErrors(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "test", "path": "/a", "value": 99},
            {"op": "add", "path": "/never", "value": True},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        patches = [
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "add", "path": "/a/-1", "value": 0}],
            [{"op": "replace", "path": "/a/2", "value": 0}],
            [{"op": "replace", "path": "/a/-", "value": 0}],
            [{"op": "remove", "path": "/a/x"}],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, patch)

    def test_missing_parent(self) -> None:
        for op in (
            {"op": "add", "path": "/missing/child", "value": 1},
            {"op": "copy", "from": "/a", "path": "/missing/child"},
            {"op": "move", "from": "/a", "path": "/missing/child"},
        ):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [op])

    def test_missing_targets(self) -> None:
        for op in (
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "test", "path": "/missing", "value": 1},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "move", "from": "/missing", "path": "/b"},
        ):
            with self.subTest(op=op):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, [op])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_string_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_add_into_scalar_parent(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_root_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "bogus", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
