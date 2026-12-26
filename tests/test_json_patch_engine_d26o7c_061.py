import copy
import unittest

from repo_ready.json_patch_engine_d26o7c_061 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_pointer_is_empty(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_resolves_through_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}, {"": 2}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for pointer in ("/xs/2", "/xs/01", "/xs/-", "/xs/-1", "/xs/a", "/missing", "/xs/0/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class JsonPatchOperationsTestCase(unittest.TestCase):
    def test_add_member_and_array_positions(self) -> None:
        doc = {"xs": [1, 3]}
        patch = [
            {"op": "add", "path": "/xs/1", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 4},
            {"op": "add", "path": "/xs/4", "value": 5},
            {"op": "add", "path": "/name", "value": "n"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"xs": [1, 2, 3, 4, 5], "name": "n"})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "xs": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/xs/1"}]
        self.assertEqual(apply_patch(doc, patch), {"xs": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"b": 2}},
            {"op": "replace", "path": "/xs/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": 2}, "xs": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "xs": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/xs/0", "path": "/xs/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op_passes_on_equal_values(self) -> None:
        doc = {"a": [1, {"b": None}], "s": "x"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/s", "value": "x"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_does_not_mutate_input_or_patch_values(self) -> None:
        doc = {"a": {"b": [1, 2]}}
        value = {"nested": [1]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/b/-", "value": value},
                {"op": "remove", "path": "/a/b/0"},
            ],
        )
        result["a"]["b"][1]["nested"].append(2)
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"nested": [1]})


class JsonPatchAtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "xs": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "remove", "path": "/a/b"},
            {"op": "remove", "path": "/a/b"},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)


class JsonPatchErrorsTestCase(unittest.TestCase):
    def assert_patch_error(self, doc: object, operation: dict) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        cases = [
            {"op": "add", "path": "/xs/3", "value": 0},
            {"op": "add", "path": "/xs/01", "value": 0},
            {"op": "add", "path": "/xs/-1", "value": 0},
            {"op": "remove", "path": "/xs/2"},
            {"op": "remove", "path": "/xs/-"},
            {"op": "replace", "path": "/xs/2", "value": 0},
            {"op": "test", "path": "/xs/x", "value": 1},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_patch_error(doc, operation)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        cases = [
            {"op": "add", "path": "/missing/child", "value": 0},
            {"op": "add", "path": "/a/child", "value": 0},
            {"op": "remove", "path": "/missing"},
            {"op": "replace", "path": "/missing", "value": 0},
            {"op": "move", "from": "/missing", "path": "/b"},
            {"op": "copy", "from": "/missing", "path": "/b"},
            {"op": "test", "path": "/missing", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_patch_error(doc, operation)

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_patch_error(doc, {"op": "move", "from": "", "path": "/a/x"})

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        self.assert_patch_error({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self) -> None:
        cases = [
            "not-an-object",
            {"path": "/a"},
            {"op": "add"},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_patch_error({"a": 1}, operation)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
