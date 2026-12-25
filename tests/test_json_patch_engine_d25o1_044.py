import copy
import unittest

from repo_ready.json_patch_engine_d25o1_044 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_invalid_escape_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"x": 2}], "": 3}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/x"), 2)
        self.assertEqual(resolve_pointer(doc, "/"), 3)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_rejects_bad_indices_on_resolve(self) -> None:
        doc = {"items": [1, 2]}
        for pointer in ("/items/01", "/items/-", "/items/2", "/items/x", "/items/-1"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "name": "x"})

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [{"op": "replace", "path": "/a", "value": {"x": 1}}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": {"x": 1}, "b": [9, 2]})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": [1]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": "1"}])

    def test_escaped_keys_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1},
            [
                {"op": "move", "from": "/a~1b", "path": "/m~0n"},
                {"op": "test", "path": "/m~0n", "value": 1},
            ],
        )
        self.assertEqual(result, {"m~n": 1})


class TestAtomicityAndInputs(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input_or_patch_values(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/c", "value": value}])
        self.assertEqual(doc, snapshot)
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/list/3", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/list/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/list/-1", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/list/2"})
        self.assert_fails(doc, {"op": "remove", "path": "/list/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/list/x", "value": 0})

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        self.assert_fails(doc, {"op": "add", "path": "/missing/child", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a/b/c", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/a/missing"})
        self.assert_fails(doc, {"op": "replace", "path": "/missing", "value": 0})
        self.assert_fails(doc, {"op": "copy", "from": "/missing", "path": "/c"})
        self.assert_fails(doc, {"op": "move", "from": "/missing", "path": "/c"})
        self.assert_fails(doc, {"op": "test", "path": "/missing", "value": 0})

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "bogus", "path": "/a"})
        self.assert_fails(doc, {"path": "/a"})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "copy", "path": "/b"})
        self.assert_fails(doc, {"op": "remove"})
        self.assert_fails(doc, {"op": "add", "path": "b", "value": 1})
        self.assert_fails(doc, {"op": "remove", "path": ""})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "add", "path": "/b", "value": 1})
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, ["not an operation"])


if __name__ == "__main__":
    unittest.main()
