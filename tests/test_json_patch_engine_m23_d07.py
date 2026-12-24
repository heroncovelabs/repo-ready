import copy
import unittest

from repo_ready.json_patch_engine_m23_d07 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_a_key(self) -> None:
        self.assertEqual(resolve_pointer({"": 1}, "/"), 1)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_traverses_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 5}]}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 5)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class ApplyPatchOperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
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
        doc = {"a": [1, {"b": None}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_keys(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})

    def test_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": [1], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"nested": []}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "remove", "path": "/b/c"},
                {"op": "add", "path": "/v", "value": value},
            ],
        )
        self.assertEqual(doc, original)
        result["v"]["nested"].append(1)
        self.assertEqual(value, {"nested": []})


class ApplyPatchFailureTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "remove", "path": "/a/b"},
                ],
            )
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        patches = [
            [{"op": "add", "path": "/a/3", "value": 0}],
            [{"op": "add", "path": "/a/01", "value": 0}],
            [{"op": "add", "path": "/a/-1", "value": 0}],
            [{"op": "remove", "path": "/a/2"}],
            [{"op": "remove", "path": "/a/-"}],
            [{"op": "replace", "path": "/a/-", "value": 0}],
            [{"op": "copy", "from": "/a/5", "path": "/b"}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPointerError):
                apply_patch(doc, patch)

    def test_missing_parent(self) -> None:
        patches = [
            [{"op": "add", "path": "/x/y", "value": 1}],
            [{"op": "add", "path": "/s/y", "value": 1}],
            [{"op": "move", "from": "/s", "path": "/x/y"}],
            [{"op": "replace", "path": "/missing", "value": 1}],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPointerError):
                apply_patch({"s": "text"}, patch)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        for target in ("/a/b", "/a/b/c"):
            with self.subTest(target=target), self.assertRaisesRegex(
                JsonPatchError, "own descendant"
            ):
                apply_patch(doc, [{"op": "move", "from": "/a", "path": target}])
        self.assertEqual(doc, {"a": {"b": {}}})

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_remove_root_is_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        patches = [
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove", "path": "a"}],
            [{"op": "remove", "path": 1}],
            ["not an object"],
        ]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(JsonPatchError):
                apply_patch({"a": 1}, patch)

    def test_patch_must_be_a_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
