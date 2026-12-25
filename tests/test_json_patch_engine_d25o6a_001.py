import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_001 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTest(unittest.TestCase):
    def test_root_pointer_has_no_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])

    def test_unescapes_tilde_sequences(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n/~01"), ["a/b", "m~n", "~1"])

    def test_empty_tokens_are_kept(self) -> None:
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a//b"), ["a", "", "b"])

    def test_rejects_missing_leading_slash(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_rejects_invalid_escape(self) -> None:
        for pointer in ("/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)  # type: ignore[arg-type]


class ResolvePointerTest(unittest.TestCase):
    DOC = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}

    def test_rfc6901_examples(self) -> None:
        cases = {
            "": self.DOC,
            "/foo": ["bar", "baz"],
            "/foo/0": "bar",
            "/": 0,
            "/a~1b": 1,
            "/m~0n": 8,
            "/ ": 7,
        }
        for pointer, expected in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(resolve_pointer(self.DOC, pointer), expected)

    def test_does_not_mutate_input(self) -> None:
        doc = copy.deepcopy(self.DOC)
        resolve_pointer(doc, "/foo/1")
        self.assertEqual(doc, self.DOC)

    def test_rejects_bad_indices_and_missing_members(self) -> None:
        for pointer in ("/foo/2", "/foo/-", "/foo/01", "/foo/-1", "/foo/x", "/nope", "/foo/0/x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(self.DOC, pointer)


class OperationTest(unittest.TestCase):
    def test_add_object_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 3}]), {"a": 3})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_array_insert_and_append(self) -> None:
        doc = {"xs": [1, 3]}
        patch = [
            {"op": "add", "path": "/xs/1", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 4},
            {"op": "add", "path": "/xs/4", "value": 5},
        ]
        self.assertEqual(apply_patch(doc, patch), {"xs": [1, 2, 3, 4, 5]})

    def test_add_value_is_copied(self) -> None:
        value = {"inner": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(1)
        self.assertEqual(value, {"inner": []})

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
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 0}]), 0)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "xs": [1, 2, 3]}
        patch = [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "move", "from": "/xs/0", "path": "/xs/-"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a": {}, "c": 1, "xs": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_success(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_failure_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": {"0": 1}}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": {"m~n": 1}}
        patch = [
            {"op": "replace", "path": "/a~1b/m~0n", "value": 2},
            {"op": "add", "path": "/x~1y", "value": 3},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": {"m~n": 2}, "x/y": 3})


class AtomicityTest(unittest.TestCase):
    def test_failed_test_op_rolls_back_everything(self) -> None:
        doc = {"a": 1, "xs": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/xs/-", "value": 3},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_successful_patch_does_not_mutate_input(self) -> None:
        doc = {"a": {"b": 1}}
        patch = [{"op": "remove", "path": "/a/b"}]
        original_patch = copy.deepcopy(patch)
        self.assertEqual(apply_patch(doc, patch), {"a": {}})
        self.assertEqual(doc, {"a": {"b": 1}})
        self.assertEqual(patch, original_patch)


class EdgeErrorTest(unittest.TestCase):
    def assert_fails(self, doc: object, patch: list, error: type = JsonPatchError) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"xs": [1, 2]}
        for path in ("/xs/3", "/xs/01", "/xs/-1", "/xs/x", "/xs/1.0"):
            with self.subTest(path=path):
                self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}], JsonPointerError)
        for op in ({"op": "remove", "path": "/xs/2"}, {"op": "remove", "path": "/xs/-"},
                   {"op": "replace", "path": "/xs/-", "value": 0}):
            with self.subTest(op=op):
                self.assert_fails(doc, [op], JsonPointerError)

    def test_missing_parent(self) -> None:
        self.assert_fails({"a": {}}, [{"op": "add", "path": "/b/c", "value": 1}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_missing_targets(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/b", "value": 1}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}], JsonPointerError)
        self.assert_fails({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": {}}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_to_sibling_prefix_name_is_allowed(self) -> None:
        doc = {"a": 1}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            [{"op": "frobnicate", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "remove"}],
            [{"op": "remove", "path": "a"}],
            ["remove"],
        ):
            with self.subTest(patch=patch):
                self.assert_fails({"a": 1}, patch)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
