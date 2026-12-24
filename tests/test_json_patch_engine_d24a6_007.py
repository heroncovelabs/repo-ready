import copy
import unittest

from repo_ready.json_patch_engine_d24a6_007 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_parse_root_and_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescape(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])
        self.assertEqual(parse_pointer("/~10"), ["/0"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_rfc6901_examples(self) -> None:
        doc = {
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "m~n": 8,
            " ": 7,
        }
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_does_not_mutate(self) -> None:
        doc = {"a": [{"b": 1}]}
        snapshot = copy.deepcopy(doc)
        resolve_pointer(doc, "/a/0/b")
        self.assertEqual(doc, snapshot)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPointerError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/1", "value": 2},
                {"op": "add", "path": "/a/-", "value": 4},
                {"op": "add", "path": "/b", "value": {"c": True}},
            ],
        )
        self.assertEqual(result, {"a": [1, 2, 3, 4], "b": {"c": True}})
        self.assertEqual(doc, {"a": [1, 3]})

    def test_add_replaces_existing_member_and_root(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_at_end_index(self) -> None:
        self.assertEqual(apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]), [1, 2])

    def test_add_value_is_copied(self) -> None:
        value = {"x": []}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["x"].append(1)
        self.assertEqual(value, {"x": []})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        result = apply_patch(
            doc,
            [{"op": "remove", "path": "/a/1"}, {"op": "remove", "path": "/b"}],
        )
        self.assertEqual(result, {"a": [1, 3]})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a/0", "value": 9},
                {"op": "replace", "path": "/b", "value": None},
            ],
        )
        self.assertEqual(result, {"a": [9, 2], "b": None})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 5}]), 5)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        result = apply_patch(
            doc,
            [
                {"op": "move", "from": "/a/b", "path": "/c"},
                {"op": "move", "from": "/list/0", "path": "/list/-"},
            ],
        )
        self.assertEqual(result, {"a": {}, "c": 1, "list": [2, 3, 1]})

    def test_move_to_same_location_is_noop(self) -> None:
        doc = {"a": {"b": 1}}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_move_to_sibling_with_shared_prefix_text(self) -> None:
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        result["c"]["b"].append(2)
        self.assertEqual(result["a"], {"b": [1]})

    def test_test_op(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_op_distinguishes_bool_from_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"n": 1}, [{"op": "test", "path": "/n", "value": True}])
        self.assertFalse(json_equal([0], [False]))
        self.assertFalse(json_equal({"a": 1}, {"a": 1, "b": 2}))

    def test_escaped_paths_in_operations(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "move", "from": "/m~0n", "path": "/x~1y"},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "x/y": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_rollback_after_failed_test_op(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/a/-", "value": 3},
            {"op": "remove", "path": "/b/c"},
            {"op": "test", "path": "/a/0", "value": 99},
            {"op": "add", "path": "/z", "value": 0},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_rollback_after_failed_pointer(self) -> None:
        doc = {"a": [1]}
        patch = [
            {"op": "replace", "path": "/a/0", "value": 5},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": [1]})

    def test_patch_list_is_not_mutated(self) -> None:
        patch = [{"op": "add", "path": "/a", "value": [1]}]
        snapshot = copy.deepcopy(patch)
        apply_patch({}, patch)
        self.assertEqual(patch, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assert_fails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assert_fails(doc, [{"op": "add", "path": path, "value": 0}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assert_fails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assert_fails(doc, [{"op": "replace", "path": "/a/-", "value": 0}])

    def test_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])
        self.assert_fails({}, [{"op": "copy", "from": "/x", "path": "/y"}])

    def test_missing_target(self) -> None:
        self.assert_fails({}, [{"op": "remove", "path": "/a"}])
        self.assert_fails({}, [{"op": "replace", "path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "test", "path": "/a", "value": 1}])
        self.assert_fails({}, [{"op": "move", "from": "/a", "path": "/a"}])

    def test_move_into_own_descendant(self) -> None:
        self.assert_fails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails({"a": {}}, [{"op": "move", "from": "", "path": "/a/x"}])

    def test_remove_root(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_malformed_operations(self) -> None:
        for patch in (
            {"op": "add"},
            ["add"],
            [{"op": "nope", "path": "/a"}],
            [{"path": "/a"}],
            [{"op": "add", "path": 1, "value": 1}],
            [{"op": "add", "path": "/a"}],
            [{"op": "replace", "path": "/a"}],
            [{"op": "test", "path": "/a"}],
            [{"op": "move", "path": "/a"}],
            [{"op": "copy", "path": "/a", "from": 3}],
            [{"op": "add", "path": "a", "value": 1}],
        ):
            with self.subTest(patch=patch):
                self.assert_fails({"a": 1}, patch)


if __name__ == "__main__":
    unittest.main()
