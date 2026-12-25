import copy
import unittest

from repo_ready.json_patch_engine_d25o6a_013 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class PointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0"), ["a", "0"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 decodes to the literal "~1", not to "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_malformed_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", "/~~0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                parse_pointer(pointer)
        with self.assertRaises(JsonPatchError):
            parse_pointer(5)  # type: ignore[arg-type]

    def test_resolves_rfc_6901_examples(self) -> None:
        doc = {"foo": ["bar", "baz"], "": 0, "a/b": 1, "m~n": 8, " ": 7}
        self.assertIs(resolve_pointer(doc, ""), doc)
        self.assertEqual(resolve_pointer(doc, "/foo/1"), "baz")
        self.assertEqual(resolve_pointer(doc, "/"), 0)
        self.assertEqual(resolve_pointer(doc, "/a~1b"), 1)
        self.assertEqual(resolve_pointer(doc, "/m~0n"), 8)
        self.assertEqual(resolve_pointer(doc, "/ "), 7)

    def test_resolve_rejects_bad_traversal(self) -> None:
        doc = {"a": [1, 2], "s": "text"}
        for pointer in ("/missing", "/a/2", "/a/-", "/a/01", "/a/x", "/a/-1", "/s/0"):
            with self.subTest(pointer=pointer), self.assertRaises(JsonPatchError):
                resolve_pointer(doc, pointer)


class OperationTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]}
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "add", "path": "/b", "value": None}]),
            {"a": [1, 3], "b": None},
        )
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_add_existing_member_replaces_it(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_with_escaped_key(self) -> None:
        result = apply_patch({}, [{"op": "add", "path": "/x~1y~0z", "value": 1}])
        self.assertEqual(result, {"x/y~z": 1})

    def test_remove(self) -> None:
        self.assertEqual(
            apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2}
        )
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self) -> None:
        self.assertEqual(
            apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 9}]),
            {"a": [9, 2]},
        )
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 3}]), 3)

    def test_move(self) -> None:
        doc = {"a": {"b": 1}, "c": []}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/b", "path": "/c/0"}]),
            {"a": {}, "c": [1]},
        )
        self.assertEqual(
            apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/-"}]), [2, 3, 1]
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc
        )

    def test_copy_is_independent(self) -> None:
        result = apply_patch(
            {"a": {"b": [1]}},
            [
                {"op": "copy", "from": "/a", "path": "/c"},
                {"op": "add", "path": "/c/b/-", "value": 2},
            ],
        )
        self.assertEqual(result, {"a": {"b": [1]}, "c": {"b": [1, 2]}})

    def test_test_operation(self) -> None:
        doc = {"a": [1, {"b": "x"}], "n": 1, "f": False}
        patch = [
            {"op": "test", "path": "/a", "value": [1, {"b": "x"}]},
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/f", "value": False},
        ]
        self.assertEqual(apply_patch(doc, patch), doc)
        for path, value in (("/n", True), ("/f", 0), ("/a", [{"b": "x"}, 1]), ("/n", "1")):
            with self.subTest(path=path, value=value), self.assertRaises(JsonPatchError):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_value_is_copied_into_result(self) -> None:
        value = {"k": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["k"].append(2)
        self.assertEqual(value, {"k": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_input_is_never_mutated(self) -> None:
        doc = {"a": [1, 2], "b": {"c": 3}}
        snapshot = copy.deepcopy(doc)
        apply_patch(
            doc,
            [
                {"op": "add", "path": "/a/-", "value": 3},
                {"op": "remove", "path": "/b/c"},
                {"op": "move", "from": "/a/0", "path": "/b/c"},
            ],
        )
        self.assertEqual(doc, snapshot)

    def test_failed_test_op_rolls_back_earlier_operations(self) -> None:
        doc = {"a": 1, "list": [1]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 2},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, r"^operation 2: test failed"):
            apply_patch(doc, patch)
        self.assertEqual(doc, snapshot)

    def test_failure_midway_leaves_input_intact(self) -> None:
        doc = {"a": {"b": 1}}
        snapshot = copy.deepcopy(doc)
        with self.assertRaises(JsonPatchError):
            apply_patch(
                doc,
                [
                    {"op": "remove", "path": "/a/b"},
                    {"op": "remove", "path": "/a/b"},
                ],
            )
        self.assertEqual(doc, snapshot)


class EdgeErrorTestCase(unittest.TestCase):
    def assertPatchFails(self, doc: object, patch: list) -> None:
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/3", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/01", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/a/-1", "value": 0}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/2", "value": 0}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/-", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/-"}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/x"}])

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assertPatchFails(doc, [{"op": "add", "path": "/missing/b", "value": 0}])
        self.assertPatchFails(doc, [{"op": "add", "path": "/s/x", "value": 0}])
        self.assertPatchFails(doc, [{"op": "remove", "path": "/a/b"}])
        self.assertPatchFails(doc, [{"op": "replace", "path": "/a/b", "value": 0}])
        self.assertPatchFails(doc, [{"op": "copy", "from": "/nope", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/nope", "path": "/c"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "/nope", "path": "/nope"}])
        self.assertPatchFails(doc, [{"op": "test", "path": "/nope", "value": None}])

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assertPatchFails(doc, [{"op": "move", "from": "/a", "path": "/a/b"}])
        self.assertPatchFails(doc, [{"op": "move", "from": "", "path": "/a"}])
        # A sibling sharing a string prefix is not a descendant.
        result = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(result, {"ab": 1})

    def test_malformed_operations(self) -> None:
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])
        self.assertPatchFails({}, [{"path": "/a", "value": 1}])
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "value": 1}])
        self.assertPatchFails({}, [{"op": "move", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "add", "path": "a", "value": 1}])
        self.assertPatchFails({}, ["add"])
        self.assertPatchFails({}, {"op": "add"})  # type: ignore[arg-type]

    def test_cannot_remove_root(self) -> None:
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}])


if __name__ == "__main__":
    unittest.main()
