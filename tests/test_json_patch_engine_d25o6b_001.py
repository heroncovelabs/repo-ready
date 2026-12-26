import unittest

from repo_ready.json_patch_engine_d25o6b_001 import (
    PatchError,
    apply_patch,
    parse_pointer,
    unescape_token,
)


class TestPointer(unittest.TestCase):
    def test_unescape(self) -> None:
        self.assertEqual(unescape_token("a~1b"), "a/b")
        self.assertEqual(unescape_token("m~0n"), "m~n")
        self.assertEqual(unescape_token("~01"), "~1")

    def test_invalid_escape(self) -> None:
        for token in ("~", "~2", "a~"):
            with self.assertRaises(PatchError):
                unescape_token(token)

    def test_unescape_type_error(self) -> None:
        with self.assertRaises(TypeError):
            unescape_token(1)

    def test_parse_pointer(self) -> None:
        self.assertEqual(parse_pointer(""), [])
        self.assertEqual(parse_pointer("/"), [""])
        self.assertEqual(parse_pointer("/a~1b/c~0d/0"), ["a/b", "c~d", "0"])

    def test_pointer_must_start_with_slash(self) -> None:
        with self.assertRaises(PatchError):
            parse_pointer("a/b")

    def test_parse_pointer_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_pointer(None)


class TestOperations(unittest.TestCase):
    def test_add_member(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]), {"a": 1, "b": 2})

    def test_add_array_insert_and_append(self) -> None:
        doc = {"l": [1, 3]}
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]), {"l": [1, 2, 3]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 4}]), {"l": [1, 3, 4]})
        self.assertEqual(apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 4}]), {"l": [1, 3, 4]})

    def test_add_root_replaces_document(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [9]}]), [9])

    def test_remove_member_and_element(self) -> None:
        self.assertEqual(apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]), {"b": 2})
        self.assertEqual(apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/0"}]), {"l": [2, 3]})

    def test_replace(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": "x"}]), {"a": "x"})
        self.assertEqual(apply_patch([1, 2], [{"op": "replace", "path": "/1", "value": 5}]), [1, 5])

    def test_move(self) -> None:
        doc = {"a": {"x": 1}, "b": []}
        result = apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/0"}])
        self.assertEqual(result, {"a": {}, "b": [1]})

    def test_move_into_own_descendant_rejected(self) -> None:
        doc = {"a": {"b": 1}}
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
        self.assertEqual(ctx.exception.index, 0)
        self.assertEqual(doc, {"a": {"b": 1}})

    def test_move_onto_itself_is_noop(self) -> None:
        self.assertEqual(apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})

    def test_copy_is_deep(self) -> None:
        doc = {"a": {"x": [1]}}
        result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
        self.assertEqual(result, {"a": {"x": [1]}, "b": {"x": [1]}})
        result["b"]["x"].append(2)
        self.assertEqual(result["a"], {"x": [1]})

    def test_copy_missing_source(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, [{"op": "copy", "from": "/nope", "path": "/b"}])

    def test_test_op_success(self) -> None:
        self.assertEqual(apply_patch({"a": [1, {"b": None}]}, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]), {"a": [1, {"b": None}]})

    def test_test_op_bool_is_not_number(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
        with self.assertRaises(PatchError):
            apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])


class TestAtomicity(unittest.TestCase):
    def test_failed_test_rolls_back_earlier_ops(self) -> None:
        doc = {"a": 1, "l": [1, 2]}
        patch = [
            {"op": "replace", "path": "/a", "value": 99},
            {"op": "add", "path": "/l/-", "value": 3},
            {"op": "test", "path": "/a", "value": 2},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 2)
        self.assertEqual(doc, {"a": 1, "l": [1, 2]})

    def test_failed_move_rolls_back(self) -> None:
        doc = {"a": {"x": 1}, "l": [1]}
        patch = [
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "move", "from": "/a/x", "path": "/l/9"},
        ]
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, 1)
        self.assertEqual(doc, {"a": {"x": 1}, "l": [1]})

    def test_input_not_mutated_on_success(self) -> None:
        doc = {"a": [1]}
        result = apply_patch(doc, [{"op": "add", "path": "/a/-", "value": 2}])
        self.assertEqual(doc, {"a": [1]})
        self.assertEqual(result, {"a": [1, 2]})

    def test_value_is_copied_not_aliased(self) -> None:
        value = {"x": 1}
        result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
        result["a"]["x"] = 2
        self.assertEqual(value, {"x": 1})


class TestEscapingThroughPatch(unittest.TestCase):
    def test_escaped_member_names_are_addressed(self) -> None:
        doc = {"a/b": 1, "m~n": 2}
        result = apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a~1b", "value": 10},
                {"op": "test", "path": "/m~0n", "value": 2},
                {"op": "add", "path": "/x~1y", "value": 3},
            ],
        )
        self.assertEqual(result, {"a/b": 10, "m~n": 2, "x/y": 3})
        self.assertEqual(doc, {"a/b": 1, "m~n": 2})

    def test_escaped_key_in_nested_list_path(self) -> None:
        doc = {"k/1": [{"~": "v"}]}
        result = apply_patch(doc, [{"op": "copy", "from": "/k~11/0/~0", "path": "/k~11/0/c"}])
        self.assertEqual(result, {"k/1": [{"~": "v", "c": "v"}]})

    def test_slash_empty_member_name(self) -> None:
        result = apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}])
        self.assertEqual(result, {"": 2})


class TestErrors(unittest.TestCase):
    def assert_fails(self, doc, patch, index=0) -> None:
        with self.assertRaises(PatchError) as ctx:
            apply_patch(doc, patch)
        self.assertEqual(ctx.exception.index, index)

    def test_missing_parent(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a/b", "value": 1}])

    def test_array_index_out_of_range(self) -> None:
        self.assert_fails([1], [{"op": "add", "path": "/5", "value": 1}])
        self.assert_fails([1], [{"op": "remove", "path": "/1"}])
        self.assert_fails([1], [{"op": "replace", "path": "/1", "value": 1}])

    def test_invalid_array_index(self) -> None:
        for token in ("01", "-1", "a", "1.0", ""):
            self.assert_fails([1], [{"op": "replace", "path": "/" + token, "value": 1}])

    def test_dash_only_for_add(self) -> None:
        self.assert_fails([1], [{"op": "remove", "path": "/-"}])
        self.assert_fails([1], [{"op": "replace", "path": "/-", "value": 1}])

    def test_remove_missing_member(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": "/b"}])

    def test_replace_missing_member(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])

    def test_remove_whole_document(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "remove", "path": ""}])

    def test_traverse_scalar(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/a/b", "value": 1}])

    def test_bad_escape_in_path(self) -> None:
        self.assert_fails({"a": 1}, [{"op": "test", "path": "/~2", "value": 1}])

    def test_unknown_op(self) -> None:
        self.assert_fails({}, [{"op": "merge", "path": "/a"}])
        self.assert_fails({}, [{"op": ["add"], "path": "/a"}])

    def test_missing_value_and_from(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a"}])
        self.assert_fails({}, [{"op": "move", "path": "/a"}])

    def test_patch_must_be_list(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch({}, {"op": "add"})

    def test_operation_must_be_object(self) -> None:
        self.assert_fails({}, ["add"])

    def test_error_index_is_failing_operation(self) -> None:
        self.assert_fails({}, [{"op": "add", "path": "/a", "value": 1}, {"op": "remove", "path": "/zz"}], index=1)


if __name__ == "__main__":
    unittest.main()
