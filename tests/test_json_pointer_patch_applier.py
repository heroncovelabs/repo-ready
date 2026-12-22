import copy
import unittest

from repo_ready.json_pointer_patch_applier import (
    JsonPatchError,
    apply_operation,
    apply_patch,
    escape_token,
    parse_pointer,
)


class PointerTests(unittest.TestCase):
    def test_root_and_tokens(self):
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/a/b"), ["a", "b"])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("//"), ["", ""])

    def test_unescape_order(self):
        self.assertEqual(parse_pointer("/a~1b/m~0n"), ["a/b", "m~n"])
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_escape_roundtrip(self):
        self.assertEqual(escape_token("a/b~c"), "a~1b~0c")
        self.assertEqual(parse_pointer("/" + escape_token("a/b~c")), ["a/b~c"])

    def test_invalid_pointers(self):
        for bad in ("a", "/a~", "/a~2", "/~x"):
            with self.assertRaises(JsonPatchError, msg=bad):
                parse_pointer(bad)
        with self.assertRaises(JsonPatchError):
            parse_pointer(None)  # type: ignore[arg-type]


class ApplyTests(unittest.TestCase):
    def test_add_member_and_replace_existing(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]), {"a": 2})

    def test_add_array_positions(self):
        doc = {"x": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/0", "value": 0}])["x"], [0, 1, 2])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/2", "value": 3}])["x"], [1, 2, 3])
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/x/-", "value": 3}])["x"], [1, 2, 3])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]), [1, 3])

    def test_replace(self):
        self.assertEqual(apply_patch({"a": {"b": 1}}, [{"op": "replace", "path": "/a/b", "value": 9}]), {"a": {"b": 9}})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 7}]), 7)

    def test_test_op_success(self):
        doc = {"a": [1, {"b": None}], "c": True}
        for path, value in (("/a/1/b", None), ("/c", True), ("/a", [1, {"b": None}]), ("", doc)):
            self.assertEqual(apply_patch(doc, [{"op": "test", "path": path, "value": value}]), doc)

    def test_test_op_failure(self):
        doc = {"a": 1, "c": True, "d": {"x": 1}}
        cases = (("/a", 2), ("/a", True), ("/c", 1), ("/a", "1"), ("/d", {"x": 1, "y": 2}), ("/d", [1]))
        for path, value in cases:
            with self.assertRaises(JsonPatchError, msg=(path, value)):
                apply_patch(doc, [{"op": "test", "path": path, "value": value}])

    def test_test_int_float_equal(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_escaped_keys(self):
        doc = {"a/b": 1, "m~n": 2}
        out = apply_patch(doc, [
            {"op": "replace", "path": "/a~1b", "value": 10},
            {"op": "remove", "path": "/m~0n"},
        ])
        self.assertEqual(out, {"a/b": 10})

    def test_sequential_ops(self):
        out = apply_patch({}, [
            {"op": "add", "path": "/a", "value": []},
            {"op": "add", "path": "/a/-", "value": 1},
            {"op": "test", "path": "/a/0", "value": 1},
            {"op": "replace", "path": "/a/0", "value": 2},
        ])
        self.assertEqual(out, {"a": [2]})

    def test_empty_patch_returns_equal_copy(self):
        doc = {"a": [1]}
        out = apply_patch(doc, [])
        self.assertEqual(out, doc)
        self.assertIsNot(out, doc)

    def test_empty_string_key(self):
        self.assertEqual(apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]), {"": 2})

    def test_tuple_patch_accepted(self):
        self.assertEqual(apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)), {"a": 1})


class ImmutabilityTests(unittest.TestCase):
    def test_inputs_not_mutated(self):
        doc = {"a": [1, 2], "b": {"c": 1}}
        patch = [
            {"op": "add", "path": "/a/-", "value": {"n": [1]}},
            {"op": "remove", "path": "/b/c"},
            {"op": "replace", "path": "/a/0", "value": 9},
        ]
        doc_before, patch_before = copy.deepcopy(doc), copy.deepcopy(patch)
        out = apply_patch(doc, patch)
        self.assertEqual(doc, doc_before)
        self.assertEqual(patch, patch_before)
        out["a"][2]["n"].append(2)
        self.assertEqual(patch, patch_before)

    def test_failed_patch_leaves_input_intact(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/zzz"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_apply_operation(self):
        doc = {"a": 1}
        self.assertEqual(apply_operation(doc, {"op": "add", "path": "/b", "value": 2}), {"a": 1, "b": 2})
        self.assertEqual(doc, {"a": 1})

    def test_deterministic(self):
        doc = {"a": [1, 2, 3]}
        patch = [{"op": "remove", "path": "/a/1"}]
        self.assertEqual(apply_patch(doc, patch), apply_patch(doc, patch))


class ErrorTests(unittest.TestCase):
    def assert_fails(self, doc, op):
        with self.assertRaises(JsonPatchError, msg=op):
            apply_patch(doc, [op])

    def test_missing_target(self):
        self.assert_fails({"a": 1}, {"op": "remove", "path": "/b"})
        self.assert_fails({"a": 1}, {"op": "replace", "path": "/b", "value": 1})
        self.assert_fails({"a": 1}, {"op": "test", "path": "/b", "value": 1})
        self.assert_fails({"a": 1}, {"op": "add", "path": "/b/c", "value": 1})

    def test_array_index_errors(self):
        doc = [1, 2]
        self.assert_fails(doc, {"op": "add", "path": "/3", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/2"})
        self.assert_fails(doc, {"op": "replace", "path": "/2", "value": 0})
        self.assert_fails(doc, {"op": "remove", "path": "/-"})
        self.assert_fails(doc, {"op": "replace", "path": "/-", "value": 0})
        self.assert_fails(doc, {"op": "test", "path": "/-", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/01", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/-1", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/a", "value": 0})
        self.assert_fails(doc, {"op": "add", "path": "/", "value": 0})

    def test_scalar_traversal(self):
        self.assert_fails({"a": 1}, {"op": "add", "path": "/a/b", "value": 1})
        self.assert_fails({"a": 1}, {"op": "remove", "path": "/a/b"})
        self.assert_fails({"a": 1}, {"op": "replace", "path": "/a/b", "value": 1})
        self.assert_fails(5, {"op": "add", "path": "/a", "value": 1})
        self.assert_fails(5, {"op": "remove", "path": "/a"})
        self.assert_fails(5, {"op": "replace", "path": "/a", "value": 1})

    def test_remove_root(self):
        self.assert_fails({"a": 1}, {"op": "remove", "path": ""})

    def test_malformed_operations(self):
        doc = {"a": 1}
        self.assert_fails(doc, {"path": "/a", "value": 1})
        self.assert_fails(doc, {"op": "move", "from": "/a", "path": "/b"})
        self.assert_fails(doc, {"op": "copy", "from": "/a", "path": "/b"})
        self.assert_fails(doc, {"op": 1, "path": "/a"})
        self.assert_fails(doc, {"op": ["add"], "path": "/a", "value": 1})
        self.assert_fails(doc, {"op": "add", "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "/b"})
        self.assert_fails(doc, {"op": "replace", "path": "/a"})
        self.assert_fails(doc, {"op": "test", "path": "/a"})
        self.assert_fails(doc, {"op": "add", "path": 1, "value": 1})
        self.assert_fails(doc, {"op": "add", "path": "a", "value": 1})
        self.assert_fails(doc, "add")  # type: ignore[arg-type]

    def test_malformed_patch(self):
        for bad in ("add", b"x", {"op": "add"}, None, 3):
            with self.assertRaises(JsonPatchError, msg=bad):
                apply_patch({}, bad)  # type: ignore[arg-type]

    def test_null_value_allowed(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/a", "value": None}]), {"a": None})

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(JsonPatchError, ValueError))


if __name__ == "__main__":
    unittest.main()
