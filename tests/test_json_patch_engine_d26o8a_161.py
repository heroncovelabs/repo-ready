import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_161 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_parse_rejects_malformed_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_rejects_bad_traversal(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a": {"b": [1, 2, 3]}, "c": "x"}
        self.original = copy.deepcopy(self.doc)

    def tearDown(self) -> None:
        self.assertEqual(self.doc, self.original)

    def test_add(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "add", "path": "/d", "value": {"e": 1}},
                {"op": "add", "path": "/a/b/0", "value": 0},
                {"op": "add", "path": "/a/b/-", "value": 4},
                {"op": "add", "path": "/a/b/5", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": {"b": [0, 1, 2, 3, 4, 5]}, "c": "x", "d": {"e": 1}})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch(self.doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            self.doc, [{"op": "remove", "path": "/c"}, {"op": "remove", "path": "/a/b/1"}]
        )
        self.assertEqual(result, {"a": {"b": [1, 3]}})

    def test_replace(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "replace", "path": "/c", "value": "y"},
                {"op": "replace", "path": "/a/b/2", "value": 30},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1, 2, 30]}, "c": "y"})

    def test_move(self) -> None:
        result = apply_patch(
            self.doc,
            [
                {"op": "move", "from": "/c", "path": "/a/c"},
                {"op": "move", "from": "/a/b/0", "path": "/a/b/-"},
            ],
        )
        self.assertEqual(result, {"a": {"b": [2, 3, 1], "c": "x"}})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch(self.doc, [{"op": "move", "from": "/c", "path": "/c"}]), self.doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(self.doc, [{"op": "copy", "from": "/a", "path": "/z"}])
        result["z"]["b"].append(9)
        self.assertEqual(result["a"], {"b": [1, 2, 3]})

    def test_test_operation(self) -> None:
        patch = [
            {"op": "test", "path": "/a/b", "value": [1, 2, 3]},
            {"op": "test", "path": "/c", "value": "x"},
        ]
        self.assertEqual(apply_patch(self.doc, patch), self.doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        self.assertEqual(apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": 1.0}]), {"n": 1})

    def test_escaped_paths(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "~/": 2})


class AtomicityAndErrorTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1], "b": "keep"}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 2},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a/0", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_edge_errors(self) -> None:
        doc = {"a": [1, 2], "o": {"k": 1}}
        cases = {
            "index beyond end": {"op": "add", "path": "/a/3", "value": 0},
            "leading zero index": {"op": "add", "path": "/a/01", "value": 0},
            "negative index": {"op": "replace", "path": "/a/-1", "value": 0},
            "dash for remove": {"op": "remove", "path": "/a/-"},
            "missing parent": {"op": "add", "path": "/missing/x", "value": 0},
            "scalar parent": {"op": "add", "path": "/o/k/x", "value": 0},
            "missing member": {"op": "remove", "path": "/o/nope"},
            "replace missing": {"op": "replace", "path": "/nope", "value": 0},
            "move into descendant": {"op": "move", "from": "/o", "path": "/o/k/deeper"},
            "move root into child": {"op": "move", "from": "", "path": "/x"},
            "copy missing source": {"op": "copy", "from": "/nope", "path": "/x"},
            "remove root": {"op": "remove", "path": ""},
            "unknown op": {"op": "frobnicate", "path": "/a"},
            "missing value": {"op": "add", "path": "/x"},
            "missing from": {"op": "move", "path": "/x"},
            "missing path": {"op": "remove"},
            "bad escape": {"op": "add", "path": "/x~2", "value": 0},
            "not an object": "remove /a",
        }
        for name, operation in cases.items():
            with self.subTest(name), self.assertRaises(JsonPatchError):
                apply_patch(doc, [operation])
        self.assertEqual(doc, {"a": [1, 2], "o": {"k": 1}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"ab": 1}, [{"op": "move", "from": "/ab", "path": "/abc"}])
        self.assertEqual(result, {"abc": 1})

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
