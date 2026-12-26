import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_149 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class JsonPointerTestCase(unittest.TestCase):
    def test_parse_unescapes_tilde_sequences_in_order(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_parse_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_resolve_rejects_traversal_into_scalars(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class JsonPatchOperationsTestCase(unittest.TestCase):
    def test_add_object_member_and_array_positions(self) -> None:
        doc = {"list": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/new", "value": {"x": 1}},
                {"op": "add", "path": "/list/1", "value": 2},
                {"op": "add", "path": "/list/-", "value": 4},
                {"op": "add", "path": "/list/4", "value": 5},
            ],
        )
        self.assertEqual(result, {"list": [1, 2, 3, 4, 5], "new": {"x": 1}})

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
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/0", "value": 0}],
        )
        self.assertEqual(result, {"a": 9, "b": [0, 2]})

    def test_replace_requires_existing_target(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])
        with self.assertRaises(JsonPatchError):
            apply_patch([1], [{"op": "replace", "path": "/1", "value": 2}])

    def test_move(self) -> None:
        result = apply_patch(
            {"a": {"b": 1}, "list": [1, 2, 3]},
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/2"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_is_rejected(self) -> None:
        doc = {"a": {"b": {}}}
        for source, path in (("/a", "/a/b/c"), ("", "/a")):
            with self.subTest(source=source):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "move", "from": source, "path": path}])

    def test_move_to_sibling_sharing_prefix_text_is_allowed(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy_is_independent_deep_copy(self) -> None:
        result = apply_patch({"a": {"x": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        self.assertIsNot(result["a"], result["b"])
        self.assertIsNot(result["a"]["x"], result["b"]["x"])

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "c"}], "t": True}
        self.assertEqual(
            apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}]),
            doc,
        )
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])

    def test_test_distinguishes_booleans_from_numbers(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 0}, [{"op": "test", "path": "/n", "value": False}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class JsonPatchAtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_success_does_not_mutate_input_or_patch_values(self) -> None:
        doc = {"a": {"b": 1}}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/a/c", "value": value}]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": 1}})
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class JsonPatchEdgeErrorsTestCase(unittest.TestCase):
    def assert_patch_error(self, doc: object, patch: object) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_missing_parent(self) -> None:
        self.assert_patch_error({"a": {}}, [{"op": "add", "path": "/missing/child", "value": 1}])
        self.assert_patch_error({"a": 1}, [{"op": "add", "path": "/a/child", "value": 1}])

    def test_invalid_array_indices_for_add(self) -> None:
        for path in ("/list/3", "/list/01", "/list/-1", "/list/x"):
            with self.subTest(path=path):
                self.assert_patch_error({"list": [1, 2]}, [{"op": "add", "path": path, "value": 0}])

    def test_remove_missing_targets(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "remove", "path": "/b"}])
        self.assert_patch_error({"list": [1]}, [{"op": "remove", "path": "/list/1"}])
        self.assert_patch_error({"list": [1]}, [{"op": "remove", "path": "/list/-"}])
        self.assert_patch_error({"a": 1}, [{"op": "remove", "path": ""}])

    def test_copy_and_move_from_missing_source(self) -> None:
        self.assert_patch_error({}, [{"op": "copy", "from": "/nope", "path": "/x"}])
        self.assert_patch_error({}, [{"op": "move", "from": "/nope", "path": "/x"}])

    def test_malformed_operations(self) -> None:
        self.assert_patch_error({}, {"op": "add"})
        self.assert_patch_error({}, ["not an object"])
        self.assert_patch_error({}, [{"op": "frobnicate", "path": "/a"}])
        self.assert_patch_error({}, [{"op": "add", "value": 1}])
        self.assert_patch_error({}, [{"op": "add", "path": "/a"}])
        self.assert_patch_error({"a": 1}, [{"op": "move", "path": "/b"}])
        self.assert_patch_error({}, [{"op": "add", "path": "a", "value": 1}])

    def test_null_value_is_allowed(self) -> None:
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})


if __name__ == "__main__":
    unittest.main()
