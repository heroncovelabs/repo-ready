import copy
import unittest

from repo_ready.json_patch_engine_d24a6_267 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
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
        expected = {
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
        for pointer, value in expected.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(document, pointer), value)

    def test_escape_decoding_order(self) -> None:
        self.assertEqual(parse_pointer("/~01/~10"), ["~1", "/0"])

    def test_malformed_pointers(self) -> None:
        for pointer in ("a", "#/a", "/a~", "/a~2", "/~~0", None, 1):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_unresolvable_pointers(self) -> None:
        document = {"a": [1, 2], "s": "text"}
        pointers = ["/missing", "/s/0", "/a/2", "/a/-", "/a/01", "/a/-1", "/a/+1"]
        pointers += ["/a/1.0", "/a/", "/a/\u0661", "/a/" + "9" * 5000]
        for pointer in pointers:
            with self.subTest(pointer=pointer[:20]), self.assertRaises(JsonPointerError):
                resolve_pointer(document, pointer)


class TestOperations(unittest.TestCase):
    def check(self, document: object, operation: dict, expected: object) -> None:
        self.assertEqual(apply_patch(document, [operation]), expected)

    def test_add(self) -> None:
        self.check({}, {"op": "add", "path": "/a", "value": 1}, {"a": 1})
        self.check({"a": 0}, {"op": "add", "path": "/a", "value": 1}, {"a": 1})
        self.check([1, 3], {"op": "add", "path": "/1", "value": 2}, [1, 2, 3])
        self.check([1], {"op": "add", "path": "/1", "value": 2}, [1, 2])
        self.check([1], {"op": "add", "path": "/-", "value": [2]}, [1, [2]])
        self.check({"a": 1}, {"op": "add", "path": "", "value": [1]}, [1])

    def test_remove(self) -> None:
        self.check({"a": 1, "b": 2}, {"op": "remove", "path": "/a"}, {"b": 2})
        self.check([1, 2, 3], {"op": "remove", "path": "/1"}, [1, 3])

    def test_replace(self) -> None:
        self.check({"a": 1}, {"op": "replace", "path": "/a", "value": None}, {"a": None})
        self.check([1, 2], {"op": "replace", "path": "/0", "value": 9}, [9, 2])
        self.check({"a": 1}, {"op": "replace", "path": "", "value": 5}, 5)

    def test_move(self) -> None:
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a/b", "path": "/c"}, {"a": {}, "c": 1})
        self.check([1, 2, 3], {"op": "move", "from": "/0", "path": "/2"}, [2, 3, 1])
        self.check({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": ""}, {"b": 1})
        self.check({"a": 1}, {"op": "move", "from": "/a", "path": "/a"}, {"a": 1})
        self.check({"a": 1}, {"op": "move", "from": "", "path": ""}, {"a": 1})

    def test_copy_is_independent(self) -> None:
        patch = [
            {"op": "copy", "from": "/a", "path": "/b"},
            {"op": "add", "path": "/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch({"a": [1]}, patch), {"a": [1], "b": [1, 2]})

    def test_copy_into_own_child(self) -> None:
        self.check({"a": 1}, {"op": "copy", "from": "", "path": "/b"}, {"a": 1, "b": {"a": 1}})

    def test_successful_test(self) -> None:
        document = {"n": 1, "o": {"x": [True, None], "y": "z"}}
        for path, value in (("/n", 1.0), ("/o", {"y": "z", "x": [True, None]})):
            self.check(document, {"op": "test", "path": path, "value": value}, document)

    def test_failing_test(self) -> None:
        cases = [(1, True), (True, 1), (0, False), (None, 0), ("1", 1), ([1, 2], [2, 1])]
        cases += [([1], [1, 2]), ({"a": 1}, {"a": 1, "b": 2}), ([True], [1])]
        for actual, expected in cases:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(JsonPatchTestFailed):
                    apply_patch({"v": actual}, [{"op": "test", "path": "/v", "value": expected}])

    def test_unknown_members_are_ignored(self) -> None:
        self.check({}, {"op": "add", "path": "/a", "value": 1, "extra": 2}, {"a": 1})

    def test_invalid_operations(self) -> None:
        document = {"a": {"b": 1}, "l": [1]}
        operations = [
            "add",
            {"path": "/a"},
            {"op": "merge", "path": "/a"},
            {"op": ["add"], "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "/x"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/x"},
            {"op": "remove", "path": ""},
            {"op": "remove", "path": "/missing"},
            {"op": "remove", "path": "/l/-"},
            {"op": "replace", "path": "/missing", "value": 1},
            {"op": "add", "path": "/missing/x", "value": 1},
            {"op": "add", "path": "/l/2", "value": 1},
            {"op": "add", "path": "/a/b/c", "value": 1},
            {"op": "move", "from": "/a", "path": "/a/c"},
            {"op": "move", "from": "/missing", "path": "/missing"},
            {"op": "copy", "from": "bad", "path": "/x"},
            {"op": "add", "path": "/x", "value": float("nan")},
            {"op": "add", "path": "/x", "value": (1,)},
            {"op": "add", "path": "/x", "value": {1: 2}},
        ]
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(JsonPatchError):
                apply_patch(document, [operation])

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


class TestAtomicity(unittest.TestCase):
    def test_failure_leaves_inputs_untouched(self) -> None:
        document = {"a": [1, 2], "b": {"c": 3}}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"new": []}},
            {"op": "add", "path": "/a/2/new/-", "value": 1},
            {"op": "remove", "path": "/b/c"},
            {"op": "move", "from": "/a", "path": "/b/a"},
            {"op": "test", "path": "/b", "value": None},
        ]
        original_document, original_patch = copy.deepcopy(document), copy.deepcopy(patch)

        with self.assertRaises(JsonPatchTestFailed) as caught:
            apply_patch(document, patch)

        self.assertEqual(caught.exception.operation_index, 4)
        self.assertTrue(str(caught.exception).startswith("operation 4: "))
        self.assertEqual(document, original_document)
        self.assertEqual(patch, original_patch)

    def test_result_shares_nothing_with_inputs(self) -> None:
        document = {"a": [1]}
        value = {"b": []}

        result = apply_patch(document, [{"op": "add", "path": "/v", "value": value}])
        result["a"].append(2)
        result["v"]["b"].append(2)

        self.assertEqual(document, {"a": [1]})
        self.assertEqual(value, {"b": []})

    def test_shared_references_are_separated(self) -> None:
        shared: list = []
        result = apply_patch([shared, shared], [{"op": "add", "path": "/0/-", "value": 1}])

        self.assertEqual(result, [[1], []])

    def test_circular_document_is_rejected(self) -> None:
        document: list = []
        document.append(document)

        with self.assertRaises(JsonPatchError) as caught:
            apply_patch(document, [])

        self.assertIsNone(caught.exception.operation_index)

    def test_deep_nesting_does_not_recurse(self) -> None:
        document: list = []
        for _ in range(10_000):
            document = [document]

        result = apply_patch(document, [{"op": "test", "path": "", "value": document}])

        self.assertIsNot(result, document)


if __name__ == "__main__":
    unittest.main()
