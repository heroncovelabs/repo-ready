import copy
import unittest

from repo_ready.json_patch_engine_d26o8b_037 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescaping_order(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_pointers(self) -> None:
        for pointer in ("a", "/~", "/~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolve_rfc6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertEqual(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_errors(self) -> None:
        doc = {"foo": ["bar"], "n": 1}
        for pointer in ("/missing", "/foo/1", "/foo/-", "/foo/01", "/foo/x", "/n/0"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPatchError):
                    resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": {"c": 1}}]),
            {"a": [1, 2], "b": {"c": 1}},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 9}]),
            {"a": [1, 9, 2]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 3}]),
            {"a": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 3}]),
            {"a": [1, 2, 3]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_add_replaces_existing_member(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2}
        )

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "remove", "path": "/a/1"}]),
            {"a": [1, 3], "b": 1},
        )

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": "x"}
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/b", "value": "y"}]),
            {"a": [1, 2], "b": "y"},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 7}]),
            {"a": [7, 2], "b": "x"},
        )
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/c"}]),
            {"a": {}, "c": 1, "list": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/2"}]),
            {"a": {"b": 1}, "list": [2, 3, 1]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc
        )

    def test_copy(self) -> None:
        doc = {"a": {"b": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}])
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1]}})
        self.assertIsNot(result["a"], result["c"])

    def test_test(self) -> None:
        doc = {"a": [1, {"b": "x"}], "t": True, "f": 1.0}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/t", "value": True},
            {"op": "test", "path": "/f", "value": 1},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)

    def test_test_distinguishes_bool_and_number(self) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": True}, [{"op": "test", "path": "/t", "value": 1}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"t": [0]}, [{"op": "test", "path": "/t", "value": [False]}])

    def test_escaped_paths(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        patch = [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "move", "from": "/m~0n", "path": "/x~1y~0z"},
        ]
        self.assertEqual(apply_patch(doc, patch), {"a/b": 10, "x/y~z": 2})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 99},
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertIn("operation 2", str(ctx.exception))
        self.assertEqual(doc, snapshot)

    def test_success_does_not_mutate_inputs(self) -> None:
        doc = {"a": {"b": [1]}}
        value = {"nested": [1]}
        patch = [{"op": "add", "path": "/a/c", "value": value}]
        result = apply_patch(doc, patch)
        self.assertEqual(doc, {"a": {"b": [1]}})
        result["a"]["c"]["nested"].append(2)
        self.assertEqual(value, {"nested": [1]})
        result["a"]["b"].append(2)
        self.assertEqual(doc, {"a": {"b": [1]}})


class ErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc, patch) -> None:
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        for path in ("/a/3", "/a/01", "/a/-1", "/a/x", "/a/1.0"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "add", "path": path, "value": 0}])
        for path in ("/a/2", "/a/-"):
            with self.subTest(path=path):
                self.assertPatchFails(doc, [{"op": "remove", "path": path}])
                self.assertPatchFails(doc, [{"op": "replace", "path": path, "value": 0}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "n": 1}
        self.assertPatchFails(doc, [{"op": "add", "path": "/x/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/n/y", "value": 1}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/missing"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/missing", "value": 1}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/missing", "value": 1}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/missing", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/missing", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/n", "path": "/x/y"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": ""}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {"c": 1}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b/d"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])
        # A sibling sharing a string prefix is not a descendant.
        self.assertEqual(
            apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}]),
            {"ab": 1},
        )

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assertPatchFails(doc, {"op": "remove", "path": "/a"})
        self.assertPatchFails(doc, ["remove"])
        self.assertPatchFails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "add", "value": 1}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/a"}])
        self.assertPatchFails(doc, [{"op": "copy", "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": 1, "path": "/b"}])
        self.assertPatchFails(doc, [{"op": "add", "path": "a", "value": 1}])


if __name__ == "__main__":
    unittest.main()
