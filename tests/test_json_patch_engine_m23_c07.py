import copy
import unittest

from repo_ready.json_patch_engine_m23_c07 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", "/~/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]


class ResolvePointerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0, "nested": {"x": [{"y": 2}]}}

    def test_rfc6901_examples(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)
        self.assertEqual(resolve_pointer(self.doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(self.doc, "/"), 0)
        self.assertEqual(resolve_pointer(self.doc, "/nested/x/0/y"), 2)

    def test_result_does_not_alias_input(self) -> None:
        before = copy.deepcopy(self.doc)
        resolve_pointer(self.doc, "/foo").append("qux")
        self.assertEqual(self.doc, before)

    def test_traversal_errors(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/-", "/foo/01", "/foo/x", "/a~1b/c"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(self.doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/qux", "value": 1}]), {"foo": ["bar", "baz"], "qux": 1})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/1", "value": "x"}]), {"foo": ["bar", "x", "baz"]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/2", "value": "x"}]), {"foo": ["bar", "baz", "x"]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/foo/-", "value": "x"}]), {"foo": ["bar", "baz", "x"]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(doc, {"foo": ["bar", "baz"]})

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_remove(self) -> None:
        doc = {"foo": ["bar", "qux", "baz"], "x": 1}
        result = apply_patch(doc, [{"op": "remove", "path": "/foo/1"}, {"op": "remove", "path": "/x"}])
        self.assertEqual(result, {"foo": ["bar", "baz"]})
        self.assertEqual(doc, {"foo": ["bar", "qux", "baz"], "x": 1})

    def test_replace(self) -> None:
        doc = {"baz": "qux", "foo": [1, 2]}
        result = apply_patch(
            doc,
            [{"op": "replace", "path": "/baz", "value": "boo"}, {"op": "replace", "path": "/foo/0", "value": 9}],
        )
        self.assertEqual(result, {"baz": "boo", "foo": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}])
        self.assertEqual(result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}})
        arr = {"foo": ["all", "grass", "cows", "eat"]}
        result = apply_patch(arr, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}])
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_to_sibling_with_shared_prefix_string(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_does_not_alias(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"baz": "qux", "foo": ["a", 2, "c"], "n": 1, "o": {"x": 1, "y": [True]}}
        patch = [
            {"op": "test", "path": "/baz", "value": "qux"},
            {"op": "test", "path": "/foo/1", "value": 2},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/o", "value": {"y": [True], "x": 1}},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_operation_distinguishes_booleans_and_numbers(self) -> None:
        for value in (True, "1", [1], None):
            with self.subTest(value=value), self.assertRaises(JsonPatchError):
                apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": value}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y~z": 2})

    def test_result_does_not_alias_patch_values(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        before = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 9},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, before)

    def test_failure_on_later_operation_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        before = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "replace", "path": "/a/b", "value": 2}, {"op": "remove", "path": "/zzz"}])
        self.assertEqual(doc, before)


class ErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            for path in ("/a/2", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assertPatchFails(doc, [{"op": op, "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])
        self.assertPatchFails({"a": [1]}, [{"op": "copy", "from": "/a/0", "path": "/b/c"}])

    def test_missing_targets(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 0}])
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])
        self.assertPatchFails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
