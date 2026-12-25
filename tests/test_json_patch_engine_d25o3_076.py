import copy
import unittest

from repo_ready.json_patch_engine_d25o3_076 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(resolve_pointer({"a": 1}, ""), {"a": 1})

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_rejects_bad_array_tokens_and_missing_members(self) -> None:
        doc = {"list": [1, 2], "n": 3}
        for pointer in ("/list/01", "/list/-", "/list/2", "/list/-1", "/list/x", "/missing", "/n/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/bar", "value": 1}]), {"foo": [1, 2], "bar": 1})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/1", "value": 9}]), {"foo": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/2", "value": 9}]), {"foo": [1, 2, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/-", "value": 9}]), {"foo": [1, 2, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [0]}]), [0])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a~1b", "value": 0}])["a/b"], 0)

    def test_remove(self) -> None:
        doc = {"foo": [1, 2, 3], "bar": 1}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/bar"}]), {"foo": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/foo/1"}]), {"foo": [1, 3], "bar": 1})

    def test_replace(self) -> None:
        doc = {"foo": [1, 2], "bar": 1}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/bar", "value": "x"}]), {"foo": [1, 2], "bar": "x"})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/foo/0", "value": 7}]), {"foo": [7, 2], "bar": 1})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/c"}]),
            {"a": {}, "list": [1, 2, 3], "c": 1},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/2"}])["list"],
            [2, 3, 1],
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/a/1/b", "y"), ("/t", 1), ("/n", True), ("/a", [1])):
            with self.subTest(path=path):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": [1, 2]}
        original = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}, {"op": "remove", "path": "/a/0"}])
        self.assertEqual(doc, original)
        value["nested"].append(1)
        self.assertEqual(result, {"a": [2], "b": {"nested": []}})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failed_later_operation_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 5}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(doc, original)


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/list/3", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/list/01", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/list/-1", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/2"}])
        self.assert_fails(doc, [{"op": "remove", "path": "/list/-"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/list/-", "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_fails(doc, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/x"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/x", "value": 0}])
        self.assert_fails(doc, [{"op": "copy", "from": "/x", "path": "/y"}])
        self.assert_fails(doc, [{"op": "move", "from": "/x", "path": "/y"}])
        self.assert_fails(doc, [{"op": "test", "path": "/x", "value": 0}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add"})
        self.assert_fails(doc, ["add"])
        self.assert_fails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "value": 1}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "copy", "path": "/b"}])
        self.assert_fails(doc, [{"op": "remove", "path": 5}])
        self.assert_fails(doc, [{"op": "remove", "path": ""}])
        self.assert_fails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
