import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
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

    def test_empty_token_is_valid_key(self) -> None:
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a": [{"b/c": 1}, {"d~e": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a/0/b~1c"), 1)
        self.assertEqual(resolve_pointer(doc, "/a/1/d~0e"), 2)

    def test_rejects_bad_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for pointer in ("/a/01", "/a/-1", "/a/x", "/a/2", "/a/-"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)

    def test_rejects_traversal_into_scalar(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_to_object_and_array(self) -> None:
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

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2, 3]},
            [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}],
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        result = apply_patch(
            {"a": 1, "b": [1, 2]},
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "replace", "path": "", "value": {}}]), {})

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/d"},
                {"op": "move", "from": "/c/0", "path": "/c/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": [2, 3, 1], "d": 1})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_passes(self) -> None:
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        for doc, value in (({"a": 1}, True), ({"a": False}, 0), ({"a": [1]}, [True])):
            with self.subTest(doc=doc), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": "/a", "value": value}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_all_changes(self) -> None:
        doc = {"a": {"b": [1, 2]}, "c": 1}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "remove", "path": "/c"},
            {"op": "test", "path": "/a/b/0", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_input_or_patch(self) -> None:
        doc = {"a": [1]}
        value = {"x": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
        result["a"].append(2)
        result["b"]["x"].append(2)
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(value, {"x": [1]})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc: object, patch: object) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)  # type: ignore[arg-type]
        self.assertEqual(doc, snapshot)

    def test_add_with_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])

    def test_add_index_past_end(self) -> None:
        self.assert_fails({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 1}])

    def test_add_leading_zero_index(self) -> None:
        self.assert_fails({"a": [1]}, [{"op": "add", "path": "/a/00", "value": 1}])

    def test_add_into_scalar(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_remove_missing_member_and_index(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_fails({"a": [1]}, [{"op": "remove", "path": "/a/1"}])
        self.assert_fails({"a": [1]}, [{"op": "remove", "path": "/a/-"}])

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_replace_missing_target(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": 1}, [{"op": "move", "from": "", "path": "/b"}])

    def test_move_and_copy_missing_source(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "move", "from": "/x", "path": "/b"}])
        self.assert_fails({"a": 1}, [{"op": "copy", "from": "/x", "path": "/b"}])

    def test_test_missing_path(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "add"})
        self.assert_fails({}, ["add"])
        self.assert_fails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails({}, [{"op": "add", "path": "/a"}])
        self.assert_fails({}, [{"op": "move", "path": "/a"}])
        self.assert_fails({}, [{"op": "add", "path": 3, "value": 1}])


if __name__ == "__main__":
    unittest.main()
