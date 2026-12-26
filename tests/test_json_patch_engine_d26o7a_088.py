import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_088 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTests(unittest.TestCase):
    def test_root_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        doc = {"a": 1}
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)

    def test_invalid_array_indices(self) -> None:
        doc = {"list": [1, 2]}
        for pointer in ("/list/01", "/list/-", "/list/2", "/list/-1", "/list/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(doc, pointer)

    def test_cannot_traverse_scalar(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": 1}, "/a/b")


class OperationTests(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"foo": ["bar", "baz"]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/foo/1", "value": "qux"},
                {"op": "add", "path": "/foo/-", "value": "end"},
                {"op": "add", "path": "/foo/4", "value": "last"},
                {"op": "add", "path": "/new", "value": {"x": 1}},
            ],
        )
        self.assertEqual(
            result, {"foo": ["bar", "qux", "baz", "end", "last"], "new": {"x": 1}}
        )
        self.assertEqual(doc, {"foo": ["bar", "baz"]})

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
            [{"op": "replace", "path": "/a", "value": 9}, {"op": "replace", "path": "/b/1", "value": 7}],
        )
        self.assertEqual(result, {"a": 9, "b": [1, 7]})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_replace_missing_target_fails(self) -> None:
        with self.assertRaises(JsonPointerError):
            apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])

    def test_move(self) -> None:
        result = apply_patch(
            {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
            [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        )
        self.assertEqual(
            result, {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
        )
        self.assertEqual(
            apply_patch([1, 2, 3, 4], [{"op": "move", "from": "/1", "path": "/3"}]), [1, 3, 4, 2]
        )

    def test_move_to_same_location_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_move_into_own_descendant_fails(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_sibling_with_shared_prefix_is_allowed(self) -> None:
        result = apply_patch({"a": 1, "ab": {}}, [{"op": "move", "from": "/a", "path": "/ab/x"}])
        self.assertEqual(result, {"ab": {"x": 1}})

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"x": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/b"},
                {"op": "add", "path": "/b/x/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": True}], "n": 1, "s": "x~/y"}
        patch = [
            {"op": "test", "path": "/a", "value": [1.0, {"b": True}]},
            {"op": "test", "path": "/n", "value": 1},
            {"op": "test", "path": "/s", "value": "x~/y"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])

    def test_escaped_paths_in_operations(self) -> None:
        result = apply_patch(
            {"a/b": 1, "m~n": 2},
            [
                {"op": "replace", "path": "/a~1b", "value": 3},
                {"op": "move", "from": "/m~0n", "path": "/~0~1"},
            ],
        )
        self.assertEqual(result, {"a/b": 3, "~/": 2})


class AtomicityTests(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
            {"op": "add", "path": "/c", "value": 3},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_input_and_values_are_not_shared(self) -> None:
        value = {"inner": [1]}
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(2)
        result["a"]["b"].append(2)
        self.assertEqual(value, {"inner": [1]})
        self.assertEqual(doc, {"a": {"b": [1]}})


class EdgeErrorTests(unittest.TestCase):
    def assert_fails(self, doc: object, operation: object, error: type = JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_missing_parent(self) -> None:
        self.assert_fails({}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)

    def test_add_index_out_of_range(self) -> None:
        self.assert_fails([1], {"op": "add", "path": "/2", "value": 1}, JsonPointerError)

    def test_add_leading_zero_index(self) -> None:
        self.assert_fails([1], {"op": "add", "path": "/01", "value": 1}, JsonPointerError)

    def test_remove_missing_and_root(self) -> None:
        self.assert_fails({"a": 1}, {"op": "remove", "path": "/b"}, JsonPointerError)
        self.assert_fails([1], {"op": "remove", "path": "/-"}, JsonPointerError)
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""}, JsonPointerError)

    def test_add_into_scalar_parent(self) -> None:
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1}, JsonPointerError)

    def test_copy_missing_source(self) -> None:
        self.assert_fails({}, {"op": "copy", "from": "/x", "path": "/y"}, JsonPointerError)

    def test_malformed_operations(self) -> None:
        for operation in (
            "add",
            {"path": "/a"},
            {"op": "bogus", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "from": 1, "path": "/a"},
            {"op": "test", "path": "/a"},
        ):
            with self.subTest(operation=operation):
                self.assert_fails({"a": 1}, operation)

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
