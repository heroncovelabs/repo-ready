import copy
import unittest

from repo_ready.json_patch_engine_d24a6_282 import (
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
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "num": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/x", "/num/a"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root_and_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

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
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/n", "value": 1.0}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1]}])

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [{"op": "add", "path": "/x~1y", "value": 3}, {"op": "remove", "path": "/m~0n"}],
        )
        self.assertEqual(result, {"a/b": 1, "x/y": 3})


class RollbackAndErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        self.assertPatchFails(
            doc,
            [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "add", "path": "/list/-", "value": 2},
                {"op": "remove", "path": "/a"},
                {"op": "test", "path": "/list", "value": []},
            ],
        )

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for patch in (
            [{"op": "add", "path": "/list/3", "value": 0}],
            [{"op": "add", "path": "/list/01", "value": 0}],
            [{"op": "add", "path": "/list/-1", "value": 0}],
            [{"op": "remove", "path": "/list/2"}],
            [{"op": "remove", "path": "/list/-"}],
            [{"op": "replace", "path": "/list/x", "value": 0}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for patch in (
            [{"op": "add", "path": "/missing/child", "value": 0}],
            [{"op": "add", "path": "/s/child", "value": 0}],
            [{"op": "remove", "path": "/a/missing"}],
            [{"op": "replace", "path": "/missing", "value": 0}],
            [{"op": "move", "from": "/missing", "path": "/x"}],
            [{"op": "copy", "from": "/a/missing", "path": "/x"}],
            [{"op": "remove", "path": ""}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "add", "path": "b", "value": 1}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add"})  # type: ignore[arg-type]

    def test_error_names_failing_operation(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: test failed"):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "test", "path": "/a", "value": 2}])


if __name__ == "__main__":
    unittest.main()
