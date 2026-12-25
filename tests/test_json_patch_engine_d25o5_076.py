import copy
import unittest

from repo_ready.json_patch_engine_d25o5_076 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0/"), ["a", "0", ""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rfc6901_examples(self) -> None:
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


class OperationsTestCase(unittest.TestCase):
    def apply(self, doc, patch):
        original = copy.deepcopy(doc)
        result = apply_patch(doc, patch)
        self.assertEqual(doc, original, "input document was mutated")
        return result

    def test_add(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        self.assertEqual(self.apply(doc, [{"op": "add", "path": "/foo/1", "value": "q"}]),
                         {"foo": ["bar", "q", "baz"]})
        self.assertEqual(self.apply(doc, [{"op": "add", "path": "/foo/-", "value": "q"}]),
                         {"foo": ["bar", "baz", "q"]})
        self.assertEqual(self.apply(doc, [{"op": "add", "path": "/foo/2", "value": "q"}]),
                         {"foo": ["bar", "baz", "q"]})
        self.assertEqual(self.apply(doc, [{"op": "add", "path": "/foo", "value": 1}]), {"foo": 1})
        self.assertEqual(self.apply(doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(1)
        self.assertEqual(value, {"x": []})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        self.assertEqual(self.apply(doc, [{"op": "remove", "path": "/a"}]), {"b": [1, 2, 3]})
        self.assertEqual(self.apply(doc, [{"op": "remove", "path": "/b/1"}]), {"a": 1, "b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        self.assertEqual(self.apply(doc, [{"op": "replace", "path": "/a", "value": 9}]),
                         {"a": 9, "b": [1, 2]})
        self.assertEqual(self.apply(doc, [{"op": "replace", "path": "/b/0", "value": 9}]),
                         {"a": 1, "b": [9, 2]})
        self.assertEqual(self.apply(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        result = self.apply(doc, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}])
        self.assertEqual(result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}})
        doc = {"foo": ["all", "grass", "cows", "eat"]}
        result = self.apply(doc, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}])
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(self.apply(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = self.apply(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1.0, "a/b": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "c"}]},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/a~1b", "value": 1},
        ]
        self.assertEqual(self.apply(doc, patch), doc)

    def test_test_is_type_strict(self) -> None:
        for actual, expected in ((1, True), (0, False), ("1", 1), ([1], {"0": 1}), (None, 0)):
            with self.subTest(actual=actual, expected=expected), self.assertRaises(JsonPatchError):
                apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        result = self.apply(doc, [
            {"op": "replace", "path": "/a~1b/m~0n", "value": 2},
            {"op": "copy", "from": "/a~1b", "path": "/~0~1"},
        ])
        self.assertEqual(result, {"a/b": {"m~n": 2}, "~/": {"m~n": 2}})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_rollback_after_failed_later_operation(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/c", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, original)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchError(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for op in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ):
            with self.subTest(op=op):
                self.assertPatchError(doc, [op])

    def test_missing_parents(self) -> None:
        doc = {"a": {}, "s": "text"}
        for op in (
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/s/0", "value": 1},
            {"op": "remove", "path": "/a/b"},
            {"op": "replace", "path": "/a/b", "value": 1},
            {"op": "move", "from": "/a", "path": "/x/y"},
            {"op": "test", "path": "/x/y", "value": 1},
        ):
            with self.subTest(op=op):
                self.assertPatchError(doc, [op])

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchError({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchError({"a": [1]}, [{"op": "move", "from": "", "path": "/a/0"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "remove", "path": ""}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchError({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
