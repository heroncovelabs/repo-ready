import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_113 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])
        self.assertEqual(parse_pointer("/"), [""])

    def test_unescaping(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/a~", "/a~2", "/~x"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]

    def test_resolve_over_dicts_and_lists(self) -> None:
        doc = {"a/b": [1, {"m~n": "x"}], "": 0}
        self.assertEqual(resolve_pointer(doc, "/a~1b/1/m~0n"), "x")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertIs(resolve_pointer(doc, ""), doc)

    def test_resolve_errors(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/01", "/a/-", "/a/x", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": {"c": 1}}]),
            {"a": [1, 3], "b": {"c": 1}},
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [0]}]), [0])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a", "value": 0}]), {"a": 0})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3], "b": 1})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/b", "value": 9}]), {"a": [1, 2], "b": 9})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 9}]), {"a": [9, 2], "b": 1})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": "x"}]), "x")

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/c"}]),
            {"a": {}, "c": 1, "list": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/-"}]),
            {"a": {"b": 1}, "list": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": None}], "t": True, "n": 1}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": None}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/t", "value": True},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/t", 1), ("/n", True), ("/a", [1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_does_not_mutate_input_or_alias_values(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 1}}
        snapshot = copy.deepcopy(doc)
        value = {"nested": [1]}
        result = apply_patch(
            doc,
            [
                {"op": "add", "path": "/v", "value": value},
                {"op": "remove", "path": "/a/0"},
                {"op": "replace", "path": "/b/c", "value": 2},
            ],
        )
        self.assertEqual(doc, snapshot)
        self.assertEqual(value, {"nested": [1]})
        result["v"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})


class RollbackTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "replace", "path": "/a/b", "value": 2},
                    {"op": "remove", "path": "/missing"},
                ],
            )
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assert_patch_fails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_patch_fails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/a/x", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "remove", "path": "/a/2"}])
        self.assert_patch_fails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assert_patch_fails(doc, [{"op": "replace", "path": "/a/-", "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assert_patch_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/s/y", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "remove", "path": "/a/b"}])
        self.assert_patch_fails(doc, [{"op": "replace", "path": "/a/b", "value": 0}])
        self.assert_patch_fails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}])
        self.assert_patch_fails(doc, [{"op": "move", "from": "/nope", "path": "/c"}])
        self.assert_patch_fails(doc, [{"op": "move", "from": "/nope", "path": "/nope"}])
        self.assert_patch_fails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_patch_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b"}])
        self.assert_patch_fails(doc, [{"op": "move", "from": "", "path": "/a"}])
        # A sibling sharing a string prefix is not a descendant.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_patch_fails(doc, {"op": "add"})  # type: ignore[arg-type]
        self.assert_patch_fails(doc, ["add"])
        self.assert_patch_fails(doc, [{"op": "bogus", "path": "/a"}])
        self.assert_patch_fails(doc, [{"path": "/a"}])
        self.assert_patch_fails(doc, [{"op": "add", "value": 1}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_patch_fails(doc, [{"op": "replace", "path": "/a"}])
        self.assert_patch_fails(doc, [{"op": "test", "path": "/a"}])
        self.assert_patch_fails(doc, [{"op": "move", "path": "/b"}])
        self.assert_patch_fails(doc, [{"op": "copy", "path": "/b"}])
        self.assert_patch_fails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
