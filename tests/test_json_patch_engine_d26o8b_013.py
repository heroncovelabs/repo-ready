import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_013 import (
    JsonPatchError,
    JsonPointerError,
    PatchTestFailedError,
    apply_patch,
    get_pointer,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape(self) -> None:
        with self.assertRaises(JsonPointerError):
            unescape_token("a~2")
        with self.assertRaises(JsonPointerError):
            unescape_token("trailing~")

    def test_parse(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c~0d"), ["a/b", "c~d"])
        with self.assertRaises(JsonPointerError):
            parse_pointer("no-slash")
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_get_over_dict_and_list(self) -> None:
        doc = {"a/b": [10, {"c": True}]}
        self.assertEqual(get_pointer(doc, "/a~1b/0"), 10)
        self.assertIs(get_pointer(doc, "/a~1b/1/c"), True)
        self.assertEqual(get_pointer(doc, ""), doc)

    def test_get_errors(self) -> None:
        doc = {"a": [1], "s": "x"}
        for bad in ("/missing", "/a/1", "/a/-", "/a/01", "/a/x", "/s/0", "/s/k"):
            with self.assertRaises(JsonPointerError, msg=bad):
                get_pointer(doc, bad)


class TestOperations(unittest.TestCase):
    def test_add_object_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_list_insert_and_append(self) -> None:
        doc = {"l": [1, 2, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 9}])["l"], [1, 9, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 9}])["l"], [1, 2, 3, 9])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/3", "value": 9}])["l"], [1, 2, 3, 9])

    def test_add_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2]})

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]), {"a": 5})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": []}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/0"}]),
            {"a": {}, "b": [1]},
        )

    def test_move_onto_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"l": [1, 2]}, [{"op": "move", "from": "/l/0", "path": "/l/0"}]), {"l": [1, 2]})

    def test_move_into_own_descendant_rejected(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(out, {"a": {"x": [1]}, "b": {"x": [1]}})
        out["b"]["x"].append(2)
        self.assertEqual(out["a"], {"x": [1]})

    def test_test_op_success(self) -> None:
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_op_distinguishes_bool_and_int(self) -> None:
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(PatchTestFailedError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_atomic_rollback_after_failed_test(self) -> None:
        doc = {"a": 1, "l": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/l/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(PatchTestFailedError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"l": [1]}
        patch = [{"op": "add", "path": "/l/-", "value": {"k": 1}}]
        snapshot = copy.deepcopy(doc)
        patch_snapshot = copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(out, {"l": [1, {"k": 1}]})
        self.assertEqual(doc, snapshot)
        self.assertEqual(patch, patch_snapshot)

    def test_escaped_keys_in_operations(self) -> None:
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}, {"op": "add", "path": "/m~0n", "value": 2}])
        self.assertEqual(out, {"a/b": 1, "m~n": 2})


class TestErrors(unittest.TestCase):
    def assertFails(self, doc, patch, exc=JsonPatchError) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(exc):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_missing_parent(self) -> None:
        self.assertFails({}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_invalid_array_index(self) -> None:
        self.assertFails({"l": [1]}, [{"op": "add", "path": "/l/5", "value": 1}], JsonPointerError)
        self.assertFails({"l": [1]}, [{"op": "add", "path": "/l/-1", "value": 1}], JsonPointerError)
        self.assertFails({"l": [1]}, [{"op": "add", "path": "/l/01", "value": 1}], JsonPointerError)
        self.assertFails({"l": [1]}, [{"op": "remove", "path": "/l/1"}], JsonPointerError)
        self.assertFails({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}], JsonPointerError)

    def test_remove_and_replace_missing(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)

    def test_remove_root_rejected(self) -> None:
        self.assertFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_and_copy_missing_source(self) -> None:
        self.assertFails({"a": 1}, [{"op": "move", "from": "/x", "path": "/y"}], JsonPointerError)
        self.assertFails({"a": 1}, [{"op": "copy", "from": "/x", "path": "/y"}], JsonPointerError)

    def test_test_missing_target(self) -> None:
        self.assertFails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        self.assertFails({}, {"op": "add"})
        self.assertFails({}, [42])
        self.assertFails({}, [{"path": "/a", "value": 1}])
        self.assertFails({}, [{"op": 1, "path": "/a"}])
        self.assertFails({}, [{"op": "add", "value": 1}])
        self.assertFails({}, [{"op": "add", "path": 3, "value": 1}])
        self.assertFails({}, [{"op": "add", "path": "/a"}])
        self.assertFails({}, [{"op": "replace", "path": "/a"}])
        self.assertFails({}, [{"op": "test", "path": "/a"}])
        self.assertFails({}, [{"op": "move", "path": "/a"}])
        self.assertFails({}, [{"op": "copy", "path": "/a", "from": 1}])
        self.assertFails({}, [{"op": "frobnicate", "path": "/a"}])

    def test_bad_pointer_in_operation(self) -> None:
        self.assertFails({"a": 1}, [{"op": "add", "path": "a", "value": 1}], JsonPointerError)

    def test_non_list_patch(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})

    def test_failure_after_success_rolls_back_everything(self) -> None:
        doc = {"a": [1]}
        self.assertFails(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": 2},
                {"op": "replace", "path": "/zz", "value": 3},
            ],
            JsonPointerError,
        )


if __name__ == "__main__":
    unittest.main()
