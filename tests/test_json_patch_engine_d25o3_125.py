import copy
import unittest

from repo_ready.json_patch_engine_d25o3_125 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestJsonPointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~2", "/a~", 5):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [{"m~n": 1}], "": 2}
        self.assertEqual(resolve_pointer(doc, "/a~1b/0/m~0n"), 1)
        self.assertEqual(resolve_pointer(doc, "/"), 2)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"list": [1, 2], "num": 3}
        for pointer in ("/missing", "/list/2", "/list/01", "/list/-", "/list/x", "/num/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": None}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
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
            [{"op": "replace", "path": "/a", "value": "x"}, {"op": "replace", "path": "/b/0", "value": 9}],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/c"}, {"op": "move", "from": "/list/0", "path": "/list/-"}],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": True}], "~/": "x"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": True}]},
            {"op": "test", "path": "/~0~1", "value": "x"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_uses_json_equality(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_values_are_copied_from_patch(self) -> None:
        value = {"nested": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class TestAtomicity(unittest.TestCase):
    def test_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "remove", "path": "/b/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_rollback_after_failed_move(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "add", "path": "/x", "value": 1}, {"op": "move", "from": "/a/b", "path": "/missing/c"}])
        self.assertEqual(doc, {"a": {"b": 1}})


class TestEdgeErrors(unittest.TestCase):
    def assert_fails(self, doc, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/list/3", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/list/01", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/list/-1", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/list/2"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/list/-"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/list/x", "value": 0}], JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, [{"op": "add", "path": "/missing/b", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/a/b", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/missing"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/missing", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "copy", "from": "/missing", "path": "/b"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "test", "path": "/missing", "value": 0}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a/x"}])
        # A sibling sharing a textual prefix is not a descendant.
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, {"op": "add"})
        self.assert_fails({}, ["add"])
        self.assert_fails({}, [{"path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "add", "value": 1}])
        self.assert_fails({}, [{"op": "add", "path": "/a"}])
        self.assert_fails({"a": 1}, [{"op": "move", "path": "/b"}])
        self.assert_fails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails({}, [{"op": "add", "path": "a", "value": 1}], JsonPointerError)

    def test_remove_root_rejected(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_error_message_names_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, r"^operation 1: "):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "remove", "path": "/b"}])


if __name__ == "__main__":
    unittest.main()
