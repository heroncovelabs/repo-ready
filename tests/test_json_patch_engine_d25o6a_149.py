import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_149 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_bad_escapes(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": [10, 20]}]}
        snapshot = copy.deepcopy(doc)
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x/1"), 20)
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "scalar": 3}
        for pointer in ("/missing", "/list/2", "/list/-", "/list/01", "/list/-1", "/list/x", "/scalar/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/b", "value": {"c": 1}},
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": True}])
        self.assertEqual(result, {"a/b~c": True})

    def test_add_value_is_copied(self) -> None:
        value = {"nested": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}])
        self.assertEqual(result, {"b": [1, 3]})
        self.assertEqual(doc, {"a": 1, "b": [1, 2, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})
        self.assertEqual(doc, {"a": {"b": 1}, "list": [1, 2, 3]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_to_sibling_with_shared_prefix(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": [0]}, [{"op": "test", "path": "/n", "value": [False]}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/a/b"}])
        self.assertEqual(doc, snapshot)


class ErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc, patch, error=JsonPatchError) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x", "/list/1.0"):
            with self.subTest(path=path):
                self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}], JsonPointerError)
        for op in ({"op": "remove", "path": "/list/2"}, {"op": "replace", "path": "/list/-", "value": 0}):
            with self.subTest(op=op):
                self.assert_fails(doc, [op], JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)
        self.assert_fails(doc, [{"op": "test", "path": "/b", "value": 1}], JsonPointerError)
        self.assert_fails(doc, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "copy", "from": "/b", "path": "/c"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/b"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "copy", "path": "/b"}],
            [{"op": "frobnicate", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
            ["not an object"],
        ):
            with self.subTest(patch=patch):
                self.assert_fails(doc, patch)

    def test_patch_must_be_list(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
