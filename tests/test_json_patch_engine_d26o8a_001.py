import copy
import unittest

from repo_ready.json_patch_engine_d26o8a_001 import (
    JsonPatchError,
    JsonPatchTestFailed,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class TestPointer(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_token_is_a_key(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(resolve_pointer({"": 7}, "/"), 7)

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~2", "/a~", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolves_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "a/b": 1, "m~n": 8, "": 0}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)

    def test_resolve_rejects_bad_indices(self) -> None:
        doc = {"list": [1, 2]}
        for pointer in ("/list/2", "/list/-", "/list/01", "/list/-1", "/list/x", "/list/0/y"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)

    def test_resolve_missing_key(self) -> None:
        with self.assertRaises(JsonPointerError):
            resolve_pointer({"a": {}}, "/a/b")


class TestOperations(unittest.TestCase):
    def test_add_object_member_and_array_element(self) -> None:
        doc = {"foo": ["a", "c"]}
        patch = [
            {"op": "add", "path": "/bar", "value": 1},
            {"op": "add", "path": "/foo/1", "value": "b"},
            {"op": "add", "path": "/foo/-", "value": "d"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"foo": ["a", "b", "c", "d"], "bar": 1})

    def test_add_at_array_length_appends(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_replaces_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
        self.assertEqual(result, {"a/b~c": 1})

    def test_remove(self) -> None:
        doc = {"a": 1, "b": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}]
        self.assertEqual(apply_patch(doc, patch), {"b": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": 1, "b": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": {"x": True}},
            {"op": "replace", "path": "/b/0", "value": 9},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {"x": True}, "b": [9, 2]})

    def test_replace_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}
        patch = [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}]
        expected = {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
        self.assertEqual(apply_patch(doc, patch), expected)

    def test_move_array_element(self) -> None:
        doc = {"foo": ["all", "grass", "cows", "eat"]}
        patch = [{"op": "move", "from": "/foo/1", "path": "/foo/3"}]
        self.assertEqual(apply_patch(doc, patch), {"foo": ["all", "cows", "eat", "grass"]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": [1]}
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

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": None}], "c": "x"}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/c", "value": "x"},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_uses_json_equality(self) -> None:
        self.assertEqual(apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": 1.0}]), {"n": 1})
        for value in (True, "1", [1]):
            with self.subTest(value=value), self.assertRaises(JsonPatchTestFailed):
                apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": value}])

    def test_added_value_is_not_aliased_to_patch(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "replace", "path": "/a", "value": 10},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaises(JsonPatchTestFailed) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 3", str(ctx.exception))
        self.assertEqual(doc, original)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/b/-", "value": 2},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": [1]}
        apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})


class TestErrors(unittest.TestCase):
    def assert_patch_error(self, doc, patch, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        cases = [
            {"op": "add", "path": "/2", "value": 0},
            {"op": "add", "path": "/01", "value": 0},
            {"op": "add", "path": "/-1", "value": 0},
            {"op": "remove", "path": "/1"},
            {"op": "remove", "path": "/-"},
            {"op": "replace", "path": "/5", "value": 0},
            {"op": "test", "path": "/-", "value": 0},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_patch_error([1], [operation], JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_patch_error({}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)
        self.assert_patch_error({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_missing_targets(self) -> None:
        self.assert_patch_error({}, [{"op": "remove", "path": "/a"}], JsonPointerError)
        self.assert_patch_error({}, [{"op": "replace", "path": "/a", "value": 1}], JsonPointerError)
        self.assert_patch_error({}, [{"op": "test", "path": "/a", "value": 1}], JsonPointerError)
        self.assert_patch_error({}, [{"op": "copy", "from": "/a", "path": "/b"}], JsonPointerError)
        self.assert_patch_error({}, [{"op": "move", "from": "/a", "path": "/b"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_error(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_patch_error(doc, [{"op": "move", "from": "", "path": "/x"}])

    def test_move_to_sibling_with_shared_string_prefix_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_remove_root_rejected(self) -> None:
        self.assert_patch_error({"a": 1}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_malformed_operations(self) -> None:
        cases = [
            "not-an-object",
            {"path": "/a"},
            {"op": "frobnicate", "path": "/a"},
            {"op": "add", "value": 1},
            {"op": "add", "path": "/a"},
            {"op": "replace", "path": "/a"},
            {"op": "test", "path": "/a"},
            {"op": "move", "path": "/a"},
            {"op": "copy", "path": "/a"},
            {"op": "add", "path": "a", "value": 1},
            {"op": "add", "path": "/a~2", "value": 1},
        ]
        for operation in cases:
            with self.subTest(operation=operation):
                self.assert_patch_error({"a": 1}, [operation])

    def test_patch_must_be_list(self) -> None:
        self.assert_patch_error({}, {"op": "add", "path": "/a", "value": 1})


if __name__ == "__main__":
    unittest.main()
