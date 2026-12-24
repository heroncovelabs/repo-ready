import copy
import unittest

from repo_ready.json_patch_engine_m23_a07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/bad~2", "/trailing~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc_6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/01", "/foo/-", "/n/x"):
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
                {"op": "add", "path": "/b", "value": {"c": None}},
                {"op": "add", "path": "/a~1b", "value": True},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": None}, "a/b": True})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/0"}],
        )
        self.assertEqual(result, {"b": [2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/1", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [1, 9]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1.0, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/f", 0), ("/n", "1"), ("/a", [1])):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_value_is_copied_into_result(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_input_never_mutated_on_success(self) -> None:
        doc = {"a": {"b": [1]}}
        apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}, {"op": "remove", "path": "/a/b/0"}])
        self.assertEqual(doc, {"a": {"b": [1]}})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, message: str) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}], "out of range")
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/-1", "value": 0}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}], "invalid array index")
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/2", "value": 0}], "out of range")

    def test_missing_parent_and_target(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 0}], "not found")
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/b"}], "not found")
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 0}], "not found")
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}], "not found")
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}], "not a container")

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}], "own descendant")
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}], "own descendant")

    def test_remove_root_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], "root")

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frob", "path": "/a"}], "unknown op")
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}], "requires 'value'")
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}], "requires 'from'")
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}], "start with '/'")
        self.assertPatchFails({}, ["add"], "must be an object")
        with self.assertRaisesRegex(JsonPatchError, "must be a list"):
            apply_patch({}, {"op": "add"})


if __name__ == "__main__":
    unittest.main()
