import copy
import unittest

from repo_ready.json_patch_engine_m23_c07 import (
    JSONPatchError,
    JSONPatchTestError,
    JSONPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_rfc6901_examples(self) -> None:
        document = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "c%d": 2,
            "e^f": 3,
            "g|h": 4,
            "i\\j": 5,
            'k"l': 6,
            " ": 7,
            "m~n": 8,
        }
        cases = {
            "": document,
            "/foo": ["bar", "baz"],
            "/foo/0": "bar",
            "/": 0,
            "/a~1b": 1,
            "/c%d": 2,
            "/e^f": 3,
            "/g|h": 4,
            "/i\\j": 5,
            '/k"l': 6,
            "/ ": 7,
            "/m~0n": 8,
        }
        for pointer, expected in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(document, pointer), expected)

    def test_escape_decoding_order(self) -> None:
        self.assertEqual(parse_pointer("/~01/~10"), ["~1", "/0"])

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/~", "/~2", "/a~", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JSONPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        pointers = (
            "/missing",
            "/a/2",
            "/a/-",
            "/a/01",
            "/a/-1",
            "/a/+1",
            "/a/1.0",
            "/a/\u0661",
            "/a/1\n",
            "/a/" + "9" * 5000,
            "/s/0",
        )
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JSONPointerError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        cases = [
            ({"a": 1}, "/b", {"a": 1, "b": 9}),
            ({"a": 1}, "/a", {"a": 9}),
            ([1, 2], "/0", [9, 1, 2]),
            ([1, 2], "/2", [1, 2, 9]),
            ([1, 2], "/-", [1, 2, 9]),
            ({"a": 1}, "", 9),
        ]
        for document, path, expected in cases:
            with self.subTest(document=document, path=path):
                patch = [{"op": "add", "path": path, "value": 9}]
                self.assertEqual(apply_patch(document, patch), expected)

    def test_remove_and_replace(self) -> None:
        document = {"a": [1, 2, 3], "b": 0}
        patch = [
            {"op": "remove", "path": "/a/1"},
            {"op": "replace", "path": "/b", "value": None, "extra": "ignored"},
        ]
        self.assertEqual(apply_patch(document, patch), {"a": [1, 3], "b": None})
        self.assertEqual(
            apply_patch(document, [{"op": "replace", "path": "", "value": []}]), []
        )

    def test_move(self) -> None:
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]),
            [2, 3, 1],
        )
        self.assertEqual(
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a/b", "path": "/a"}]),
            {"a": 1},
        )
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1}
        )

    def test_move_rejects_own_child_and_missing_source(self) -> None:
        for source, path in (("/a", "/a/b"), ("", "/a"), ("/x", "/x")):
            with self.subTest(source=source, path=path), self.assertRaises(JSONPatchError):
                apply_patch({"a": {}}, [{"op": "move", "from": source, "path": path}])

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"n": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/n/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"n": [1]}, "b": {"n": [1, 2]}})

    def test_shared_references_do_not_alias(self) -> None:
        shared: list[int] = []
        result = apply_patch(
            {"a": shared, "b": shared}, [{"op": "add", "path": "/a/-", "value": 1}]
        )
        self.assertEqual(result, {"a": [1], "b": []})

    def test_test_uses_json_equality(self) -> None:
        document = {"n": 1, "o": {"x": [1, "2"], "y": None}}
        for path, value in (("/n", 1.0), ("/o", {"y": None, "x": [1, "2"]})):
            with self.subTest(value=value):
                patch = [{"op": "test", "path": path, "value": value}]
                self.assertEqual(apply_patch(document, patch), document)
        for path, value in (("/n", True), ("/n", "1"), ("/o/x", ["2", 1]), ("/o", {})):
            with self.subTest(value=value), self.assertRaises(JSONPatchTestError):
                apply_patch(document, [{"op": "test", "path": path, "value": value}])

    def test_invalid_operations(self) -> None:
        operations = (
            "add",
            {},
            {"op": "merge", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/b"},
            {"op": "copy", "path": "/b"},
            {"op": "add", "path": "/x/y", "value": 1},
            {"op": "add", "path": "/a/b", "value": 1},
            {"op": "add", "path": "/l/2", "value": 1},
            {"op": "remove", "path": ""},
            {"op": "remove", "path": "/x"},
            {"op": "remove", "path": "/l/-"},
            {"op": "replace", "path": "/x", "value": 1},
            {"op": "add", "path": "/b", "value": float("nan")},
            {"op": "add", "path": "/b", "value": (1,)},
            {"op": "add", "path": "/b", "value": {1: 2}},
        )
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(JSONPatchError):
                apply_patch({"a": 1, "l": [0]}, [operation])

    def test_invalid_patch_and_document(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        for document, patch in (({}, {}), ({}, "[]"), ({1}, []), (cyclic, [])):
            with self.subTest(patch=patch), self.assertRaises(JSONPatchError):
                apply_patch(document, patch)


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_inputs_untouched(self) -> None:
        document = {"a": [1, {"b": 2}], "c": 3}
        patch = [
            {"op": "add", "path": "/d", "value": {"e": []}},
            {"op": "add", "path": "/d/e/-", "value": 1},
            {"op": "remove", "path": "/a/1/b"},
            {"op": "move", "from": "/c", "path": "/a/0"},
            {"op": "test", "path": "/a/0", "value": "nope"},
        ]
        original_document = copy.deepcopy(document)
        original_patch = copy.deepcopy(patch)
        with self.assertRaises(JSONPatchTestError) as caught:
            apply_patch(document, patch)
        self.assertEqual(caught.exception.index, 4)
        self.assertIn("operation 4", str(caught.exception))
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def test_success_does_not_share_state_with_inputs(self) -> None:
        document = {"a": []}
        value = {"b": []}
        result = apply_patch(document, [{"op": "add", "path": "/c", "value": value}])
        result["a"].append(1)
        result["c"]["b"].append(1)
        self.assertEqual(document, {"a": []})
        self.assertEqual(value, {"b": []})

    def test_pointer_error_reports_index(self) -> None:
        patch = [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "bad"},
        ]
        with self.assertRaises(JSONPointerError) as caught:
            apply_patch({}, patch)
        self.assertEqual(caught.exception.index, 1)


if __name__ == "__main__":
    unittest.main()
