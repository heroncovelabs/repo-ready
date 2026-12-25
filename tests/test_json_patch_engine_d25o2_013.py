import copy
import unittest

from repo_ready.json_patch_engine_d25o2_013 import JsonPatchError, apply_patch, parse_pointer


class ParsePointerTestCase(unittest.TestCase):
    def test_empty_pointer_is_whole_document(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer("a/b")

    def test_rejects_invalid_escapes(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]


class OperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_items(self) -> None:
        doc = {"a": [1, 3]}
        patch = [
            {"op": "add", "path": "/b", "value": {"c": 1}},
            {"op": "add", "path": "/a/1", "value": 2},
            {"op": "add", "path": "/a/-", "value": 4},
            {"op": "add", "path": "/a/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 2, 3, 4, 5], "b": {"c": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_keys(self) -> None:
        patch = [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
        ]
        self.assertEqual(apply_patch({}, patch), {"a/b": 1, "m~n": 2})

    def test_add_value_is_not_aliased_to_patch(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3], "c~d": 0}
        patch = [
            {"op": "remove", "path": "/a"},
            {"op": "remove", "path": "/b/1"},
            {"op": "remove", "path": "/c~0d"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": "x"},
            {"op": "replace", "path": "/b/0", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": "x", "b": [None, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/list/0", "path": "/list/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_operation_passes(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_operation_distinguishes_bool_and_number(self) -> None:
        for doc, value in (({"v": 1}, True), ({"v": False}, 0), ({"v": "1"}, 1), ({"v": [1]}, [True])):
            with self.subTest(doc=doc, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": "/v", "value": value}])


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": {"b": [1, 2]}, "flag": True}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 3},
            {"op": "remove", "path": "/flag"},
            {"op": "replace", "path": "/a/b/0", "value": 9},
            {"op": "test", "path": "/a/b/0", "value": 1},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1, 2]}
        patch = [{"op": "remove", "path": "/a/0"}]
        patch_before = copy.deepcopy(patch)
        self.assertEqual(apply_patch(doc, patch), {"a": [2]})
        self.assertEqual(doc, {"a": [1, 2]})
        self.assertEqual(patch, patch_before)


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc: object, operation: dict) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for operation in (
            {"op": "add", "path": "/a/3", "value": 0},
            {"op": "add", "path": "/a/01", "value": 0},
            {"op": "add", "path": "/a/-1", "value": 0},
            {"op": "add", "path": "/a/x", "value": 0},
            {"op": "replace", "path": "/a/2", "value": 0},
            {"op": "replace", "path": "/a/-", "value": 0},
            {"op": "remove", "path": "/a/2"},
            {"op": "test", "path": "/a/-", "value": 0},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {"b": 1}}
        for operation in (
            {"op": "add", "path": "/x/y", "value": 0},
            {"op": "add", "path": "/a/b/c", "value": 0},
            {"op": "remove", "path": "/a/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "test", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/c"},
            {"op": "copy", "from": "/a/b", "path": "/x/y"},
            {"op": "remove", "path": ""},
        ):
            with self.subTest(operation=operation):
                self.assert_fails(doc, operation)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a/z"})

    def test_malformed_operations(self) -> None:
        for operation in (
            {"op": "frobnicate", "path": "/a"},
            {"path": "/a"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "remove"},
            {"op": "add", "path": "a", "value": 1},
            ["op", "add"],
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)  # type: ignore[arg-type]

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
