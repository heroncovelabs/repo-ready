import copy
import unittest

from repo_ready.json_patch_engine_d24a6_294 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 decodes to the literal "~1", not to "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_dicts_and_lists(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        snapshot = copy.deepcopy(doc)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": 2},
                {"op": "add", "path": "/foo/-", "value": 4},
                {"op": "add", "path": "/foo/4", "value": 5},
                {"op": "add", "path": "/bar", "value": {"x": 1}},
                {"op": "add", "path": "/bar/x", "value": 2},
            ],
        )
        self.assertEqual(result, {"foo": [1, 2, 3, 4, 5], "bar": {"x": 2}})
        self.assertEqual(doc, {"foo": [1, 3]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})
        self.assertEqual(doc, {"a": 1, "b": [1, 2, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_into_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_copy(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}]
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3 failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failed_operation_midway_leaves_input_intact(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "move", "from": "/a/b", "path": "/c"},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: object) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)  # type: ignore[arg-type]

    def test_invalid_array_indices(self) -> None:
        doc = {"l": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/l/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/l/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/l/-1", "value": 0}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/l/2", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/l/-"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/l/x", "value": 1}])

    def test_missing_parents(self) -> None:
        doc = {"a": {}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/a", "path": "/x/y"}])
        self.assertPatchFails({"s": "str"}, [{"op": "add", "path": "/s/k", "value": 1}])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "add"})
        self.assertPatchFails(doc, ["not an object"])
        self.assertPatchFails(doc, [{"path": "/a"}])
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
