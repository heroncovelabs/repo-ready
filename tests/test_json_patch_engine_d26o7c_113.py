import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_113 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_parse_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_indices_and_missing_members(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/list/x", "/nope", "/scalar/a"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["a", "c"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": "b"},
                {"op": "add", "path": "/foo/-", "value": "d"},
                {"op": "add", "path": "/foo/4", "value": "e"},
                {"op": "add", "path": "/bar", "value": {"x": 1}},
            ],
        )
        self.assertEqual(result, {"foo": ["a", "b", "c", "d", "e"], "bar": {"x": 1}})
        self.assertEqual(doc, {"foo": ["a", "c"]})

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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}})

    def test_move_array_element_and_to_self(self) -> None:
        result = apply_patch(
            {"a": [1, 2, 3, 4]},
            [{"op": "move", "from": "/a/1", "path": "/a/3"}, {"op": "move", "from": "/a", "path": "/a"}],
        )
        self.assertEqual(result, {"a": [1, 3, 4, 2]})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": 1, "b": [1, {"c": "x"}], "/": True}
        patch = [
            {"op": "test", "path": "/a", "value": 1.0},
            {"op": "test", "path": "/b", "value": [1, {"c": "x"}]},
            {"op": "test", "path": "/~1", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": True}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "~/": 2})

    def test_inputs_are_not_mutated(self) -> None:
        doc = {"a": [1, {"b": 2}]}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/v", "value": value}, {"op": "remove", "path": "/a/1"}]
        doc_before, patch_before = copy.deepcopy(doc), copy.deepcopy(patch)
        result = apply_patch(doc, patch)
        result["v"]["nested"].append(2)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)


class AtomicityAndErrorTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        for target in ("/a/b/c", "/a/x"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(JsonPatchError, "descendant"):
                    apply_patch(doc, [{"op": "move", "from": "/a", "path": target}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        patches = [
            [{"op": "add", "path": "/list/3", "value": 0}],
            [{"op": "add", "path": "/list/01", "value": 0}],
            [{"op": "add", "path": "/list/-1", "value": 0}],
            [{"op": "remove", "path": "/list/2"}],
            [{"op": "remove", "path": "/list/-"}],
            [{"op": "replace", "path": "/list/-", "value": 0}],
            [{"op": "copy", "from": "/list/5", "path": "/x"}],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, patch)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        patches = [
            [{"op": "add", "path": "/missing/child", "value": 0}],
            [{"op": "add", "path": "/a/b/c", "value": 0}],
            [{"op": "remove", "path": "/a/c"}],
            [{"op": "replace", "path": "/a/c", "value": 0}],
            [{"op": "move", "from": "/nope", "path": "/x"}],
            [{"op": "test", "path": "/a/c", "value": 1}],
            [{"op": "remove", "path": ""}],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, patch)

    def test_malformed_operations(self) -> None:
        patches = [
            [{"op": "bogus", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove", "path": 5}],
            ["not an object"],
        ]
        for patch in patches:
            with self.subTest(patch=patch):
                with self.assertRaises(JsonPatchError):
                    apply_patch({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
