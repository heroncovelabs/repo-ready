import copy
import unittest

from repo_ready.json_patch_engine_d26o7a_125 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    escape_token,
    get_pointer,
    parse_pointer,
    unescape_token,
)


class PointerTests(unittest.TestCase):
    def test_unescape_tilde1_is_slash(self):
        self.assertEqual(unescape_token("a~1b"), "a/b")

    def test_unescape_tilde0_is_tilde(self):
        self.assertEqual(unescape_token("m~0n"), "m~n")

    def test_unescape_order_tilde1_before_tilde0(self):
        # "~01" must decode to "~1" (not "/"): ~0 -> ~, then literal "1".
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_tilde_escape_rejected(self):
        for bad in ("a~", "a~2", "~"):
            with self.subTest(token=bad), self.assertRaises(JsonPointerError):
                unescape_token(bad)

    def test_escape_token_round_trip(self):
        raw = "a/b~c"
        self.assertEqual(escape_token(raw), "a~1b~0c")
        self.assertEqual(unescape_token(escape_token(raw)), raw)

    def test_parse_pointer_requires_leading_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("foo")
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])

    def test_traversal_over_dicts_and_lists(self):
        doc = {"a": [{"b": 1}, {"b": 2}], "c/d": {"e~f": "x"}}
        self.assertEqual(get_pointer(doc, "/a/1/b"), 2)
        self.assertEqual(get_pointer(doc, "/c~1d/e~0f"), "x")

    def test_traversal_rejects_bad_index_and_missing_key(self):
        doc = {"a": [1, 2]}
        for ptr in ("/a/2", "/a/-", "/a/01", "/a/+1", "/a/x", "/missing", "/a/0/z"):
            with self.subTest(pointer=ptr), self.assertRaises(JsonPointerError):
                get_pointer(doc, ptr)

    def test_input_document_not_mutated(self):
        doc = {"a": [1, {"b": 2}]}
        snapshot = copy.deepcopy(doc)
        result = apply_patch(doc, [
            {"op": "add", "path": "/a/1/c", "value": 3},
            {"op": "remove", "path": "/a/0"},
        ])
        self.assertEqual(doc, snapshot)
        self.assertEqual(result, {"a": [{"b": 2, "c": 3}]})


class OperationTests(unittest.TestCase):
    def test_add_object_member(self):
        self.assertEqual(apply_patch({}, [{"op": "add", "path": "/k", "value": 1}]), {"k": 1})

    def test_add_object_member_replaces_existing(self):
        self.assertEqual(apply_patch({"k": 1}, [{"op": "add", "path": "/k", "value": 2}]), {"k": 2})

    def test_add_array_insert_middle_and_append(self):
        doc = {"a": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/1", "value": 2}]), {"a": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 4}]), {"a": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/a/2", "value": 4}]), {"a": [1, 3, 4]})

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch({"x": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_object_and_array_member(self):
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"a": [1, 2, 3]}, [{"op": "remove", "path": "/a/1"}]), {"a": [1, 3]})

    def test_replace_object_and_array_member(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "z"}]), {"a": "z"})
        self.assertEqual(apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/0", "value": 0}]), {"a": [0, 2]})

    def test_move_object_member(self):
        self.assertEqual(
            apply_patch({"a": {"x": 1}, "b": {}}, [{"op": "move", "from": "/a/x", "path": "/b/y"}]),
            {"a": {}, "b": {"y": 1}},
        )

    def test_move_to_same_location_is_noop(self):
        doc = {"a": [1, 2]}
        self.assertEqual(apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]), doc)

    def test_move_sibling_with_shared_string_prefix_allowed(self):
        # "/a" is not a path-prefix of "/ab" at the token level.
        doc = {"a": 1, "ab": {}}
        self.assertEqual(
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}]),
            {"ab": {"x": 1}},
        )

    def test_copy_deep_copies_value(self):
        result = apply_patch({"a": {"n": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"n": [1]}, "b": {"n": [1]}})
        result["b"]["n"].append(2)
        self.assertEqual(result["a"], {"n": [1]})

    def test_test_op_passes_on_equal_value(self):
        doc = {"a": [1, {"b": None}]}
        self.assertEqual(apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), doc)

    def test_test_op_bool_not_equal_to_number(self):
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(JsonPatchTestError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])

    def test_test_op_int_equals_float(self):
        self.assertEqual(apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]), {"a": 1})

    def test_rollback_after_failed_test_op(self):
        doc = {"a": 1, "b": [1, 2]}
        snapshot = copy.deepcopy(doc)
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "remove", "path": "/b/0"},
            {"op": "test", "path": "/a", "value": 1},  # fails: working copy has a=99
        ]
        with self.assertRaises(JsonPatchTestError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, snapshot)

    def test_rollback_on_failure_discards_earlier_ops(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [
                {"op": "add", "path": "/b", "value": 2},
                {"op": "remove", "path": "/missing"},
            ])
        self.assertEqual(doc, {"a": 1})

    def test_error_reports_failing_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}])
        self.assertEqual(ctx.exception.index, 1)


class EdgeErrorTests(unittest.TestCase):
    def assertPatchFails(self, doc, patch, exc=JsonPatchError):
        with self.assertRaises(exc):
            apply_patch(doc, patch)

    def test_invalid_array_index_rejected(self):
        for path in ("/a/5", "/a/-", "/a/-1", "/a/01", "/a/x"):
            with self.subTest(path=path):
                self.assertPatchFails({"a": [1]}, [{"op": "replace", "path": path, "value": 0}], JsonPointerError)
                self.assertPatchFails({"a": [1]}, [{"op": "remove", "path": path}], JsonPointerError)

    def test_add_index_beyond_end_rejected(self):
        self.assertPatchFails({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 0}], JsonPointerError)

    def test_missing_parent_rejected(self):
        self.assertPatchFails({}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_remove_and_replace_missing_target_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "/b"}], JsonPointerError)
        self.assertPatchFails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}], JsonPointerError)

    def test_remove_root_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": ""}], JsonPointerError)

    def test_descend_into_scalar_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}], JsonPointerError)

    def test_move_prefix_into_own_descendant_rejected(self):
        self.assertPatchFails({"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_missing_source_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "move", "from": "/x", "path": "/y"}], JsonPointerError)

    def test_copy_missing_source_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "copy", "from": "/x", "path": "/y"}], JsonPointerError)

    def test_unknown_operation_rejected(self):
        self.assertPatchFails({}, [{"op": "frobnicate", "path": "/a"}])

    def test_missing_value_or_from_rejected(self):
        self.assertPatchFails({}, [{"op": "add", "path": "/a"}])
        self.assertPatchFails({}, [{"op": "test", "path": "/a"}])
        self.assertPatchFails({"a": 1}, [{"op": "copy", "path": "/b"}])

    def test_patch_must_be_list_of_objects(self):
        self.assertPatchFails({}, {"op": "add", "path": "/a", "value": 1})
        self.assertPatchFails({}, ["add"])

    def test_bad_pointer_syntax_rejected(self):
        self.assertPatchFails({"a": 1}, [{"op": "remove", "path": "a"}], JsonPointerError)
        self.assertPatchFails({"a~": 1}, [{"op": "remove", "path": "/a~"}], JsonPointerError)


if __name__ == "__main__":
    unittest.main()
