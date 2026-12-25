import copy
import unittest

from repo_ready.json_patch_engine_d25o5_137 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


class ParsePointerTestCase(unittest.TestCase):
    def test_root_and_simple_tokens(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a/0/b"), ["a", "0", "b"])

    def test_unescapes_tilde_and_slash(self) -> None:
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        # ~01 must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_rejects_invalid_pointers(self) -> None:
        for pointer in ("a/b", "/a~2", "/a~", "/~~01"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    parse_pointer(pointer)
        with self.assertRaises(JsonPointerError):
            parse_pointer(5)  # type: ignore[arg-type]


class ResolvePointerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = {"foo": ["bar", {"baz": 1}], "a/b": 2, "m~n": 3, "": 4}

    def test_traverses_dicts_and_lists(self) -> None:
        self.assertEqual(resolve_pointer(self.doc, ""), self.doc)
        self.assertEqual(resolve_pointer(self.doc, "/foo/0"), "bar")
        self.assertEqual(resolve_pointer(self.doc, "/foo/1/baz"), 1)
        self.assertEqual(resolve_pointer(self.doc, "/a~1b"), 2)
        self.assertEqual(resolve_pointer(self.doc, "/m~0n"), 3)
        self.assertEqual(resolve_pointer(self.doc, "/"), 4)

    def test_result_does_not_alias_input(self) -> None:
        original = copy.deepcopy(self.doc)
        resolve_pointer(self.doc, "/foo")[1]["baz"] = 99
        self.assertEqual(self.doc, original)

    def test_resolution_errors(self) -> None:
        for pointer in ("/missing", "/foo/2", "/foo/-", "/foo/01", "/foo/x", "/foo/0/x"):
            with self.subTest(pointer=pointer):
                with self.assertRaises(JsonPointerError):
                    resolve_pointer(self.doc, pointer)


class OperationsTestCase(unittest.TestCase):
    def test_add(self) -> None:
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/b", "value": 3}]), {"a": [1, 2], "b": 3})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 9}]), {"a": [1, 9, 2]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 9}]), {"a": [1, 2, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 9}]), {"a": [1, 2, 9]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a", "value": 0}]), {"a": 0})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "", "value": [1]}]), [1])
        self.assertEqual(doc, {"a": [1, 2]})

    def test_remove(self) -> None:
        doc = {"a": [1, 2, 3], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/b"}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3], "b": 1})

    def test_replace(self) -> None:
        doc = {"a": [1, 2], "b": 1}
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/b", "value": "x"}]), {"a": [1, 2], "b": "x"})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "/a/0", "value": 7}]), {"a": [7, 2], "b": 1})
        self.assertEqual(apply_patch(doc, [{"op": "replace", "path": "", "value": None}]), None)

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "list": [1, 2, 3]}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b"}]),
            {"a": {}, "b": 1, "list": [1, 2, 3]},
        )
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/list/0", "path": "/list/-"}]),
            {"a": {"x": 1}, "list": [2, 3, 1]},
        )
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]), doc)

    def test_copy(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_test(self) -> None:
        doc = {"n": 1, "flag": True, "s": "v", "obj": {"k": [1, 2]}}
        ok = [
            {"op": "test", "path": "/n", "value": 1.0},
            {"op": "test", "path": "/flag", "value": True},
            {"op": "test", "path": "/s", "value": "v"},
            {"op": "test", "path": "/obj", "value": {"k": [1, 2]}},
        ]
        self.assertEqual(apply_patch(doc, ok), doc)
        for value in (True, "1", 2):
            with self.subTest(value=value):
                with self.assertRaises(JsonPatchError):
                    apply_patch(doc, [{"op": "test", "path": "/n", "value": value}])
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "test", "path": "/flag", "value": 1}])

    def test_value_is_copied_into_result(self) -> None:
        value = {"inner": [1]}
        result = apply_patch({}, [{"op": "add", "path": "/v", "value": value}])
        result["v"]["inner"].append(2)
        self.assertEqual(value, {"inner": [1]})


class AtomicityTestCase(unittest.TestCase):
    def test_failed_test_op_rolls_back(self) -> None:
        doc = {"a": 1, "list": [1, 2]}
        original = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/list/-", "value": 3},
            {"op": "remove", "path": "/list/0"},
            {"op": "test", "path": "/a", "value": 1},
        ]
        with self.assertRaisesRegex(JsonPatchError, "operation 3"):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_failure_mid_patch_leaves_input_untouched(self) -> None:
        doc = {"a": {"b": [1]}}
        original = copy.deepcopy(doc)
        with self.assertRaises(JsonPointerError):
            apply_patch(doc, [
                {"op": "add", "path": "/a/b/-", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, original)


class EdgeErrorsTestCase(unittest.TestCase):
    def assert_fails(self, doc, patch, error=JsonPatchError) -> None:
        original = copy.deepcopy(doc)
        with self.assertRaises(error):
            apply_patch(doc, patch)
        self.assertEqual(doc, original)

    def test_invalid_array_indices(self) -> None:
        doc = {"a": [1, 2]}
        self.assert_fails(doc, [{"op": "add", "path": "/a/3", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/a/01", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/a/-1", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/a/2"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/a/-"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/a/2", "value": 0}], JsonPointerError)

    def test_missing_parents_and_targets(self) -> None:
        doc = {"a": {}, "s": "text"}
        self.assert_fails(doc, [{"op": "add", "path": "/x/y", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "add", "path": "/s/y", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "remove", "path": "/a/missing"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "replace", "path": "/a/missing", "value": 0}], JsonPointerError)
        self.assert_fails(doc, [{"op": "copy", "from": "/nope", "path": "/b"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "move", "from": "/nope", "path": "/b"}], JsonPointerError)
        self.assert_fails(doc, [{"op": "move", "from": "/nope", "path": "/nope"}], JsonPointerError)

    def test_move_into_own_descendant(self) -> None:
        doc = {"a": {"b": {}}}
        self.assert_fails(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assert_fails(doc, [{"op": "move", "from": "", "path": "/a"}])

    def test_malformed_operations(self) -> None:
        doc = {"a": 1}
        self.assert_fails(doc, {"op": "add"})  # type: ignore[arg-type]
        self.assert_fails(doc, ["add"])
        self.assert_fails(doc, [{"op": "frobnicate", "path": "/a"}])
        self.assert_fails(doc, [{"path": "/a"}])
        self.assert_fails(doc, [{"op": "add", "path": "/b"}])
        self.assert_fails(doc, [{"op": "move", "path": "/b"}])
        self.assert_fails(doc, [{"op": "remove", "path": ""}])
        self.assert_fails(doc, [{"op": "add", "path": "b", "value": 0}], JsonPointerError)


if __name__ == "__main__":
    unittest.main()
