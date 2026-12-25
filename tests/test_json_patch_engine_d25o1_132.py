import copy
import unittest

from repo_ready.json_patch_engine_d25o1_132 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["a", "c"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/bar", "value": 1},
                {"op": "add", "path": "/foo/1", "value": "b"},
                {"op": "add", "path": "/foo/-", "value": "d"},
                {"op": "add", "path": "/foo/4", "value": "e"},
            ],
        )
        self.assertEqual(result, {"foo": ["a", "b", "c", "d", "e"], "bar": 1})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}])
        self.assertEqual(result, {"a/b~c": True})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}])
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [{"op": "replace", "path": "/a", "value": {"x": 1}}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}, "arr": [1, 2, 3, 4]}
        result = apply_patch(
            doc,
            [
                {"op": "move", "from": "/foo/waldo", "path": "/qux/thud"},
                {"op": "move", "from": "/arr/1", "path": "/arr/3"},
            ],
        )
        self.assertEqual(
            result,
            {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}, "arr": [1, 3, 4, 2]},
        )

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_to_sibling_with_shared_prefix_string(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        for path, value in (("/n", True), ("/t", 1), ("/a", [True, {"b": "c"}])):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch({"a": [1, {"b": "c"}], "n": 1, "t": True}, [{"op": "test", "path": path, "value": value}])

    def test_added_value_is_copied(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": 2}])
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 0},
            {"op": "test", "path": "/a/0", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3 \\(test\\) failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_in_middle_rolls_back(self) -> None:
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, {"a": 1})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch, message: str = "") -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, message):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0", "/a/١"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}], "array index")
        for op in ({"op": "remove", "path": "/a/2"}, {"op": "replace", "path": "/a/2", "value": 0}):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [op], "out of range")
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}], "'-'")

    def test_missing_parents(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}], "parent does not exist")
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}], "parent does not exist")
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], "not an object or array")

    def test_missing_targets(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/b"}], "does not exist")
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}], "does not exist")
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}], "does not exist")
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}], "does not exist")
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}], "does not exist")

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}], "own descendant")
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}], "own descendant")

    def test_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], "root")

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "add"}, "list")  # type: ignore[arg-type]
        self.assertPatchFails(doc, ["add"], "must be an object")
        self.assertPatchFails(doc, [{"op": "merge", "path": "/a"}], "unknown op")
        self.assertPatchFails(doc, [{"path": "/a"}], "unknown op")
        self.assertPatchFails(doc, [{"op": "add", "value": 1}], "missing 'path'")
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}], "missing 'value'")
        self.assertPatchFails(doc, [{"op": "copy", "path": "/b"}], "missing 'from'")
        self.assertPatchFails(doc, [{"op": "add", "path": "b", "value": 1}], "start with '/'")


if __name__ == "__main__":
    unittest.main()
