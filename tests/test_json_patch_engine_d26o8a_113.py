import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_113 import (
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
        self.assertEqual(parse_pointer("/"), [""])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 5):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": 2}], "": 3}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x"), 2)
        self.assertEqual(resolve_pointer(doc, "/"), 3)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_value_is_copied(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        )
        self.assertEqual(result, {"a": [1, 3]})
        self.assertEqual(doc, {"a": [1, 2, 3], "b": 1})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": [1, 2], "b": 1},
            [
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "replace", "path": "/b", "value": "x"},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": "x"})
        self.assertEqual(apply_patch(1, [{"op": "replace", "path": "", "value": 2}]), 2)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
                {"op": "move", "from": "/a", "path": "/a"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_copy(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}]
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_passes_with_json_equality(self) -> None:
        doc = {"n": 1, "f": True, "o": {"x": [1, "s"]}, "a~b": None}
        patch = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": True},
            {"op": "test", "path": "/o", "value": {"x": [1, "s"]}},
            {"op": "test", "path": "/a~0b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        for path, value in (("/n", True), ("/f", 1), ("/s", "t"), ("/l", [1, 2])):
            with self.subTest(path=path), self.assertRaises(JsonPatchError):
                apply_patch(
                    {"n": 1, "f": True, "s": "s", "l": [1]},
                    [{"op": "test", "path": path, "value": value}],
                )


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(
                doc,
                [
                    {"op": "add", "path": "/a/-", "value": 3},
                    {"op": "remove", "path": "/b/c"},
                    {"op": "test", "path": "/a/0", "value": 99},
                ],
            )
        self.assertEqual(doc, snapshot)

    def test_failure_does_not_mutate_input_or_patch(self) -> None:
        doc = {"a": {"b": 1}}
        patch = [
            {"op": "replace", "path": "/a/b", "value": {"deep": [1]}},
            {"op": "remove", "path": "/missing"},
        ]
        patch_snapshot = copy.deepcopy(patch)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(patch, patch_snapshot)


class EdgeErrorsTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: object) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "remove", "path": "/a/-"},
            {"op": "replace", "path": "/a/-", "value": 0},
            {"op": "copy", "from": "/a/5", "path": "/b"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}, "s": "text"}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/s/0", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/a/c"},
            {"op": "move", "from": "/a/b", "path": "/x/y"},
            {"op": "test", "path": "/missing", "value": None},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {"c": 1}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/d"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/x"})
        result = apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/ab"}])
        self.assertEqual(result, {"a": {}, "ab": {"c": 1}})

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a"},
            {"op": "unknown", "path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            {"op": "remove", "path": "a"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
