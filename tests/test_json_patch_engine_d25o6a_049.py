import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_049 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_preserved(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_array_indices(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        for pointer in ("/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/x", "/bar"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)

    def test_cannot_traverse_into_scalar(self) -> None:
        with self.assertRaises(JsonPatchError):
            resolve_pointer({"a": 1}, "/a/b")


class OperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_elements(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": "qux"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/new", "value": {"x": 1}},
            ],
        )
        self.assertEqual(result, {"foo": ["bar", "qux", "baz", "end"], "new": {"x": 1}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        result = apply_patch(
            doc, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        )
        self.assertEqual(result, {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a", "value": "x"},
                {"op": "replace", "path": "/b/0", "value": 9},
            ],
        )
        self.assertEqual(result, {"a": "x", "b": [9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        result = apply_patch(doc, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}])
        self.assertEqual(
            result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
        )
        arr = {"foo": ["all", "grass", "cows", "eat"]}
        result = apply_patch(arr, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}])
        self.assertEqual(result, {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_onto_itself_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy_is_independent(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(
            doc,
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a/b": [1, {"c": None}], "n": 1, "t": True}
        patch = [
            {"op": "test", "path": "/a~1b", "value": [1, {"c": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"s": "1"}, [{"op": "test", "path": "/s", "value": 1}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_does_not_mutate_input_or_share_values(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        value = {"k": [1]}
        result = apply_patch(
            doc,
            [
                {"op": "remove", "path": "/a/0"},
                {"op": "add", "path": "/b/d", "value": value},
            ],
        )
        self.assertEqual(doc, snapshot)
        result["b"]["d"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AtomicityAndErrorsTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        self.assertPatchFails(
            doc,
            [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "remove", "path": "/b/0"},
                {"op": "test", "path": "/a", "value": 99},
            ],
        )

    def test_error_reports_operation_index(self) -> None:
        with self.assertRaisesRegex(JsonPatchError, "operation 1"):
            apply_patch(
                {"a": 1},
                [{"op": "test", "path": "/a", "value": 1}, {"op": "remove", "path": "/x"}],
            )

    def test_invalid_array_indices(self) -> None:
        doc = {"arr": [1, 2]}
        for path in ("/arr/3", "/arr/01", "/arr/-1", "/arr/x", "/arr/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for op in ("remove", "replace"):
            with self.subTest(op=op):
                self.assertPatchFails(doc, [{"op": op, "path": "/arr/-", "value": 0}])
                self.assertPatchFails(doc, [{"op": op, "path": "/arr/2", "value": 0}])

    def test_missing_parent_and_missing_target(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/b/c", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/z"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/z", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/z", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/z", "path": "/z"}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_remove_root_is_rejected(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "value": 1}],
            [{"op": "add", "path": "/b"}],
            [{"op": "move", "path": "/b"}],
            [{"op": "remove", "path": 5}],
            ["not an operation"],
        ):
            with self.subTest(patch=patch):
                self.assertPatchFails(doc, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, {"op": "remove", "path": "/a"})


if __name__ == "__main__":
    unittest.main()
