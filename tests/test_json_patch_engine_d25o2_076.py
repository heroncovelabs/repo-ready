import copy
import unittest

from repo_ready.json_patch_engine_d25o2_076 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class TestParsePointer(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)  # type: ignore[arg-type]


class TestResolvePointer(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"a/b": 1, "m~n": 2, "list": [{"x": 3}], "": 4}

    def test_traverses_dicts_and_lists(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, "/list/0/x"), 3)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 2)
        self.assertEqual(resolve_pointer(self.doc, "/"), 4)
        self.assertIs(resolve_pointer(self.doc, ""), self.doc)

    def test_rejects_bad_indices_and_missing_members(self) -> None:
        for pointer in ("/list/1", "/list/01", "/list/-", "/list/-1", "/list/x", "/nope", "/a~1b/c"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(self.doc, pointer)


class TestOperations(unittest.TestCase):
    def test_add_to_object_array_and_end(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/a/4", "value": 5},
                {"op": "add", "path": "/b", "value": {"c": None}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4, 5], "b": {"c": None}})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self) -> None:
        result = apply_patch({"a": 1, "b": [1, 2, 3]}, [{"op": "remove", "path": "/a"}, {"op": "remove", "path": "/b/1"}])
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
            {"a": {"b": 1}, "c": [1, 2, 3]},
            [{"op": "move", "from": "/a/b", "path": "/d"}, {"op": "move", "from": "/c/0", "path": "/c/-"}],
        )
        self.assertEqual(result, {"a": {}, "d": 1, "c": [2, 3, 1]})

    def test_move_to_same_path_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_independent(self) -> None:
        result = apply_patch({"a": {"b": [1]}}, [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "x"}]}]), doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])

    def test_does_not_mutate_input_or_share_values(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        original = copy.deepcopy(doc)
        value = {"v": []}
        result = apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/d", "value": value}])
        self.assertEqual(doc, original)
        value["v"].append(1)
        self.assertEqual(result["b"]["d"], {"v": []})


class TestAtomicity(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        original = copy.deepcopy(doc)
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a", "value": 2},
                    {"op": "add", "path": "/list/-", "value": 2},
                    {"op": "test", "path": "/a", "value": 1},
                ],
            )
        self.assertEqual(doc, original)

    def test_failure_midway_leaves_input_unchanged(self) -> None:
        doc = {"a": {"b": 1}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [{"op": "remove", "path": "/a/b"}, {"op": "remove", "path": "/missing"}])
        self.assertEqual(doc, original)


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc, operation, error=JsonPatchError) -> None:
        with self.assertRaises(error):
            apply_patch(doc, [operation])

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, {"op": "add", "path": "/a/3", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/01", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/-1", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/2"}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/a/-"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/a/2", "value": 0}, JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add", "path": "/x/y", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "add", "path": "/a/y", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": "/x"}, JsonPointerError)
        self.assert_fails(doc, {"op": "replace", "path": "/x", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "move", "from": "/x", "path": "/y"}, JsonPointerError)
        self.assert_fails(doc, {"op": "copy", "from": "/x", "path": "/y"}, JsonPointerError)
        self.assert_fails(doc, {"op": "test", "path": "/x", "value": 0}, JsonPointerError)
        self.assert_fails(doc, {"op": "remove", "path": ""}, JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/a/b/c"})
        self.assert_fails(doc, {"op": "move", "from": "", "path": "/a"})
        # A sibling sharing a string prefix is not a descendant.
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assert_fails({}, "add")
        self.assert_fails({}, {"path": "/a"})
        self.assert_fails({}, {"op": "frobnicate", "path": "/a"})
        self.assert_fails({}, {"op": "add", "value": 1})
        self.assert_fails({}, {"op": "add", "path": "/a"})
        self.assert_fails({"a": 1}, {"op": "move", "path": "/b"})
        self.assert_fails({}, {"op": "add", "path": "a", "value": 1}, JsonPointerError)
        with self.assertRaises(JsonPatchError):
            apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


class TestJsonEqual(unittest.TestCase):
    def test_semantics(self) -> None:
        self.assertTrue(json_equal(1, 1.0))
        self.assertTrue(json_equal({"a": [1, None]}, {"a": [1, None]}))
        self.assertFalse(json_equal(True, 1))
        self.assertFalse(json_equal(0, False))
        self.assertFalse(json_equal([1], [1, 2]))
        self.assertFalse(json_equal({"a": 1}, {"b": 1}))
        self.assertFalse(json_equal("1", 1))


if __name__ == "__main__":
    unittest.main()
