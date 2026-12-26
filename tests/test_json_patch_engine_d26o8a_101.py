import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_101 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", 3):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_rejects_bad_indices_and_scalars(self) -> None:
        doc = {"list": [1, 2], "n": 5}
        for pointer in ("/list/2", "/list/01", "/list/-", "/list/-1", "/n/x", "/missing"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add_member_insert_and_append(self) -> None:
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

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        patch = [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}]
        self.assertEqual(apply_patch(doc, patch), {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 9},
            {"op": "replace", "path": "/b", "value": None},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": [9, 2], "b": None})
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

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        patch = [
            {"op": "copy", "from": "/a", "path": "/c"},
            {"op": "add", "path": "/c/b/-", "value": 2},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_passes_with_json_equality(self) -> None:
        doc = {"a": [1, {"b": "c"}], "n": 1, "a/b": True}
        patch = [
            {"op": "test", "path": "/a", "value": [1.0, {"b": "c"}]},
            {"op": "test", "path": "/a~1b", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        patch = [
            {"op": "replace", "path": "/a~1b/m~0n", "value": 2},
            {"op": "add", "path": "/~0~1", "value": 3},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": {"m~n": 2}, "~/": 3})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        result = apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 2}])
        self.assertEqual(doc, original)
        self.assertEqual(result, {"a": {"b": [1, 2]}})

    def test_added_value_is_not_aliased(self) -> None:
        value = {"x": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(2)
        self.assertEqual(value, {"x": [1]})


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            for path in ("/a/2", "/a/-"):
                with self.subTest(op=op, path=path):
                    self.assertPatchFails(doc, [{"op": op, "path": path, "value": 0}])

    def test_missing_parent(self) -> None:
        self.assertPatchFails({"a": {}}, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_targets(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, [{"op": "remove", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/b", "value": 1}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/b", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/b", "path": "/c"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_with_shared_name_prefix_is_allowed(self) -> None:
        doc = {"a": 1, "ab": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/a"}]),
            {"ab": {"a": 1}},
        )

    def test_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": "a"}],
            ["remove"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)
        self.assertPatchFails(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
