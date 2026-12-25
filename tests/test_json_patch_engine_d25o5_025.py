import copy
import unittest

from repo_ready.json_patch_engine_d25o5_025 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_and_slash_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_indices_and_missing_members(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/missing", "/scalar/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_to_object_array_end_and_root(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
            {"op": "move", "from": "/c", "path": "/c"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "list": [2, 3, 1], "c": 1})

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation_uses_json_equality(self) -> None:
        doc = {"n": 1, "flag": True, "obj": {"x": [1, {"y": None}]}}
        passing = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/obj", "value": {"x": [1, {"y": None}]}},
            {"op": "test", "path": "/flag", "value": True},
        ]
        self.assertEqual(apply_patch(doc, passing), doc)
        for path, value in (("/n", True), ("/flag", 1), ("/obj", {"x": [1]}), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input_or_alias_patch_values(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/v", "value": value}])
        result["a"]["b"] = 2
        result["v"]["nested"].append(2)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(value, {"nested": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assert_patch_error(self, doc, operation, message: str) -> None:
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_patch_error(doc, {"op": "add", "path": "/a/3", "value": 0}, "out of range")
        self.assert_patch_error(doc, {"op": "add", "path": "/a/01", "value": 0}, "invalid array index")
        self.assert_patch_error(doc, {"op": "add", "path": "/a/x", "value": 0}, "invalid array index")
        self.assert_patch_error(doc, {"op": "remove", "path": "/a/2"}, "out of range")
        self.assert_patch_error(doc, {"op": "remove", "path": "/a/-"}, "only valid for 'add'")
        self.assert_patch_error(doc, {"op": "replace", "path": "/a/5", "value": 0}, "out of range")

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assert_patch_error(doc, {"op": "add", "path": "/x/y", "value": 0}, "not found")
        self.assert_patch_error(doc, {"op": "add", "path": "/s/y", "value": 0}, "scalar|parent")
        self.assert_patch_error(doc, {"op": "remove", "path": "/a/missing"}, "not found")
        self.assert_patch_error(doc, {"op": "replace", "path": "/missing", "value": 0}, "not found")
        self.assert_patch_error(doc, {"op": "copy", "from": "/missing", "path": "/b"}, "not found")
        self.assert_patch_error(doc, {"op": "remove", "path": ""}, "root")

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, {"op": "move", "from": "/a", "path": "/a/b/c"}, "descendant")
        result = apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}])
        self.assertEqual(result, {"a": {}, "ab": {}})

    def test_malformed_operations(self) -> None:
        self.assert_patch_error({}, {"op": "frobnicate", "path": "/a"}, "unknown op")
        self.assert_patch_error({}, {"op": "add", "path": "/a"}, "'value'")
        self.assert_patch_error({}, {"op": "move", "path": "/a"}, "'from'")
        self.assert_patch_error({}, {"op": "add", "path": "a", "value": 1}, "start with '/'")
        self.assert_patch_error({}, "not an object", "must be an object")
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
