import copy
import unittest

from repo_ready.json_patch_engine_d27o10c_111 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    json_equal,
    parse_pointer,
    resolve,
)


class PointerTests(unittest.TestCase):
    def test_empty_pointer_is_root(self):
        self.assertEqual(parse_pointer(""), [])

    def test_unescape_tilde_one_to_slash(self):
        self.assertEqual(parse_pointer("/a~1b"), ["a/b"])

    def test_unescape_tilde_zero_to_tilde(self):
        self.assertEqual(parse_pointer("/m~0n"), ["m~n"])

    def test_unescape_is_single_pass(self):
        # "~01" must decode to "~1", not "/".
        self.assertEqual(parse_pointer("/~01"), ["~1"])

    def test_invalid_escape_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~2b")

    def test_trailing_tilde_rejected(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("/a~")

    def test_pointer_must_start_with_slash(self):
        with self.assertRaises(JsonPointerError):
            parse_pointer("a/b")

    def test_resolve_traverses_dicts_and_lists(self):
        doc = {"a": [{"b": 7}, 8]}
        self.assertEqual(resolve(doc, "/a/0/b"), 7)
        self.assertEqual(resolve(doc, "/a/1"), 8)
        self.assertIs(resolve(doc, ""), doc)

    def test_resolve_applies_escapes(self):
        doc = {"a/b": {"m~n": 3}}
        self.assertEqual(resolve(doc, "/a~1b/m~0n"), 3)

    def test_resolve_missing_member_raises(self):
        with self.assertRaises(JsonPointerError):
            resolve({"a": 1}, "/b")

    def test_resolve_does_not_mutate_input(self):
        doc = {"a": [1, {"b": 2}]}
        before = copy.deepcopy(doc)
        resolve(doc, "/a/1/b")
        self.assertEqual(doc, before)


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"foo": ["bar", "baz"], "n": 1}

    def test_add_object_member(self):
        out = apply_patch(self.doc, [{"op": "add", "path": "/x", "value": 5}])
        self.assertEqual(out["x"], 5)

    def test_add_array_inserts_at_index(self):
        out = apply_patch(self.doc, [{"op": "add", "path": "/foo/1", "value": "q"}])
        self.assertEqual(out["foo"], ["bar", "q", "baz"])

    def test_add_array_dash_appends(self):
        out = apply_patch(self.doc, [{"op": "add", "path": "/foo/-", "value": "z"}])
        self.assertEqual(out["foo"], ["bar", "baz", "z"])

    def test_add_root_replaces_document(self):
        self.assertEqual(apply_patch(self.doc, [{"op": "add", "path": "", "value": [1]}]), [1])

    def test_remove_member(self):
        out = apply_patch(self.doc, [{"op": "remove", "path": "/n"}])
        self.assertNotIn("n", out)

    def test_remove_array_element(self):
        out = apply_patch(self.doc, [{"op": "remove", "path": "/foo/0"}])
        self.assertEqual(out["foo"], ["baz"])

    def test_replace_member(self):
        out = apply_patch(self.doc, [{"op": "replace", "path": "/n", "value": 2}])
        self.assertEqual(out["n"], 2)

    def test_replace_requires_existing_member(self):
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, [{"op": "replace", "path": "/nope", "value": 2}])

    def test_move_member(self):
        out = apply_patch(self.doc, [{"op": "move", "from": "/n", "path": "/m"}])
        self.assertEqual(out, {"foo": ["bar", "baz"], "m": 1})

    def test_move_onto_same_location_is_noop(self):
        out = apply_patch(self.doc, [{"op": "move", "from": "/n", "path": "/n"}])
        self.assertEqual(out, self.doc)

    def test_copy_member_is_deep(self):
        out = apply_patch(self.doc, [{"op": "copy", "from": "/foo", "path": "/bar"}])
        self.assertEqual(out["bar"], ["bar", "baz"])
        out["bar"].append("x")
        self.assertEqual(out["foo"], ["bar", "baz"])

    def test_test_op_passes_on_equal_value(self):
        out = apply_patch(self.doc, [{"op": "test", "path": "/foo/0", "value": "bar"}])
        self.assertEqual(out, self.doc)

    def test_test_op_fails_on_different_value(self):
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, [{"op": "test", "path": "/n", "value": 2}])

    def test_unknown_operation_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, [{"op": "frob", "path": "/n"}])

    def test_patch_must_be_list(self):
        with self.assertRaises(JsonPatchError):
            apply_patch(self.doc, {"op": "add", "path": "/x", "value": 1})

    def test_input_document_and_patch_not_mutated(self):
        patch = [{"op": "add", "path": "/new", "value": {"k": [1]}},
                 {"op": "move", "from": "/n", "path": "/moved"}]
        doc_before = copy.deepcopy(self.doc)
        patch_before = copy.deepcopy(patch)
        apply_patch(self.doc, patch)
        self.assertEqual(self.doc, doc_before)
        self.assertEqual(patch, patch_before)

    def test_added_value_is_not_aliased_to_patch(self):
        patch = [{"op": "add", "path": "/v", "value": [1]}]
        out = apply_patch({}, patch)
        out["v"].append(2)
        self.assertEqual(patch[0]["value"], [1])


class AtomicRollbackTests(unittest.TestCase):
    def test_failed_test_op_rolls_back_earlier_ops(self):
        doc = {"a": 1}
        patch = [
            {"op": "replace", "path": "/a", "value": 2},
            {"op": "add", "path": "/b", "value": 3},
            {"op": "test", "path": "/a", "value": 1},  # fails: a is now 2
        ]
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, {"a": 1})

    def test_failed_later_op_leaves_input_unchanged(self):
        doc = {"a": [1, 2]}
        patch = [
            {"op": "remove", "path": "/a/0"},
            {"op": "remove", "path": "/missing"},
        ]
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, patch)
        self.assertEqual(doc, {"a": [1, 2]})

    def test_move_failure_rolls_back_removal(self):
        doc = {"a": 1}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/x/y"}])
        self.assertEqual(doc, {"a": 1})


class EscapingTests(unittest.TestCase):
    def test_add_with_escaped_slash_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/a~1b", "value": 1}])
        self.assertEqual(out, {"a/b": 1})

    def test_add_with_escaped_tilde_key(self):
        out = apply_patch({}, [{"op": "add", "path": "/m~0n", "value": 1}])
        self.assertEqual(out, {"m~n": 1})

    def test_remove_with_escaped_key(self):
        out = apply_patch({"a/b": 1, "a~b": 2}, [{"op": "remove", "path": "/a~1b"}])
        self.assertEqual(out, {"a~b": 2})

    def test_invalid_escape_in_path_is_error(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": "/a~3"}])


class EdgeErrorTests(unittest.TestCase):
    def test_leading_zero_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1, 2]}, [{"op": "remove", "path": "/a/01"}])

    def test_non_numeric_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/x", "value": 0}])

    def test_negative_index_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-1"}])

    def test_add_index_past_end_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "add", "path": "/a/2", "value": 0}])

    def test_remove_index_at_length_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])

    def test_dash_rejected_for_remove_and_replace(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 0}])

    def test_missing_parent_rejected_for_add(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_missing_parent_rejected_for_copy(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])

    def test_remove_root_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "remove", "path": ""}])

    def test_move_prefix_into_descendant_rejected(self):
        doc = {"a": {"b": {}}}
        with self.assertRaises(JsonPatchError):
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])

    def test_move_root_into_descendant_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])

    def test_move_sibling_with_shared_string_prefix_allowed(self):
        out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/ab"}])
        self.assertEqual(out, {"ab": 1})

    def test_test_op_is_strict_about_bool_vs_int(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
        self.assertFalse(json_equal(0, False))
        self.assertTrue(json_equal(1, 1.0))

    def test_missing_value_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "add", "path": "/a"}])

    def test_missing_from_rejected(self):
        with self.assertRaises(JsonPatchError):
            apply_patch({}, [{"op": "move", "path": "/a"}])

    def test_error_reports_operation_index(self):
        with self.assertRaises(JsonPatchError) as ctx:
            apply_patch({}, [{"op": "add", "path": "/a", "value": 1},
                             {"op": "remove", "path": "/zz"}])
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(ctx.exception.op, "remove")


if __name__ == "__main__":
    unittest.main()
