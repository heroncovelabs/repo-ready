import copy
import unittest

from repo_ready.json_patch_engine_d27o9a_049 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailedError,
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
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_invalid_escapes_and_missing_slash(self) -> None:
        for pointer in ("/a~2", "/a~", "a/b"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_rejects_non_string_pointer(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)

    def test_resolves_through_dicts_and_lists(self) -> None:
        document = {"a/b": [{"c~d": 1}, {"e": [10, 20]}]}
        self.assertEqual(resolve_pointer(document, "/a~1b/0/c~0d"), 1)
        self.assertEqual(resolve_pointer(document, "/a~1b/1/e/1"), 20)
        self.assertIs(resolve_pointer(document, ""), document)

    def test_rejects_bad_array_indices(self) -> None:
        document = {"list": [1, 2]}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/list/x", "/list/١"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(document, pointer)

    def test_rejects_traversal_into_scalar_and_missing_member(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/b")


class ApplyPatchOperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        result = apply_patch(
            {"list": [1, 3]},
            [
                {"op": "add", "path": "/name", "value": "x"},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "name": "x"})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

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
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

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

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])
        self.assertIsNot(result["a"]["b"], result["c"]["b"])

    def test_test_operation_passes(self) -> None:
        document = {"a": [1, {"b": None}], "n": 1, "s": "x"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/s", "value": "x"},
        ]
        self.assertEqual(apply_patch(document, patch), document)

    def test_test_operation_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": [0]}, [{"op": "test", "path": "/a", "value": [False]}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "~/": 2})


class ApplyPatchAtomicityTestCase(unittest.TestCase):
    def test_does_not_mutate_input_document_or_patch(self) -> None:
        document = {"a": {"b": [1, 2]}}
        patch = [{"op": "add", "path": "/a/b/-", "value": {"c": []}}]
        document_before = copy.deepcopy(document)
        patch_before = copy.deepcopy(patch)
        result = apply_patch(document, patch)
        self.assertEqual(document, document_before)
        self.assertEqual(patch, patch_before)
        result["a"]["b"][2]["c"].append(1)
        self.assertEqual(patch, patch_before)

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        document = {"a": 1, "list": [1, 2]}
        before = copy.deepcopy(document)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 5},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(PatchTestFailedError):
            apply_patch(document, patch)
        self.assertEqual(document, before)

    def test_failed_later_operation_leaves_input_untouched(self) -> None:
        document = {"a": {"b": 1}}
        before = copy.deepcopy(document)
        with self.assertRaises(JsonPointerError):
            apply_patch(document, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/a/b"}])
        self.assertEqual(document, before)


class ApplyPatchErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, document, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(document, patch)

    def test_add_with_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}], JsonPointerError)

    def test_add_with_invalid_array_index(self) -> None:
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assertPatchFails({"list": [1, 2]}, [{"op": "add", "path": path, "value": 0}], JsonPointerError)

    def test_add_into_scalar_parent(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}], JsonPointerError)

    def test_remove_and_replace_missing_targets(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertPatchFails({"l": [1]}, [{"op": "remove", "path": "/l/1"}], JsonPointerError)
        self.assertPatchFails({"l": [1]}, [{"op": "remove", "path": "/l/-"}], JsonPointerError)
        self.assertPatchFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 0}], JsonPointerError)
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails({"a": {}}, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_move_to_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_move_and_copy_missing_source(self) -> None:
        self.assertPatchFails({}, [{"op": "move", "from": "/a", "path": "/b"}], JsonPointerError)
        self.assertPatchFails({}, [{"op": "copy", "from": "/a", "path": "/b"}], JsonPointerError)

    def test_test_on_missing_path(self) -> None:
        self.assertPatchFails({}, [{"op": "test", "path": "/a", "value": None}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a", "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
