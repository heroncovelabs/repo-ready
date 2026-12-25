import copy

import pytest

from repo_ready.json_patch_engine_d24e1_282 import (
    JSONPatchError,
    apply_patch,
    parse_pointer,
)


# --- JSON Pointer -----------------------------------------------------------

def test_parse_pointer_empty_is_root():
    assert parse_pointer("") == []


def test_parse_pointer_splits_tokens():
    assert parse_pointer("/a/b/0") == ["a", "b", "0"]


def test_parse_pointer_unescapes_tilde_one_and_tilde_zero():
    assert parse_pointer("/a~1b") == ["a/b"]
    assert parse_pointer("/m~0n") == ["m~n"]
    # ~01 must decode to "~1", not "/"
    assert parse_pointer("/~01") == ["~1"]


def test_parse_pointer_keeps_empty_token():
    assert parse_pointer("/") == [""]


@pytest.mark.parametrize("bad", ["a", "/a~", "/a~2", "/~", "~0"])
def test_parse_pointer_rejects_malformed(bad):
    with pytest.raises(JSONPatchError):
        parse_pointer(bad)


@pytest.mark.parametrize("bad", [None, 1, ["/a"]])
def test_parse_pointer_rejects_non_string(bad):
    with pytest.raises(JSONPatchError):
        parse_pointer(bad)


# --- add --------------------------------------------------------------------

def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_overwrites_existing_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_inserts_at_index():
    doc = {"l": [1, 3]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/1", "value": 2}]) == {"l": [1, 2, 3]}


def test_add_array_end_with_dash_and_with_length_index():
    assert apply_patch({"l": [1]}, [{"op": "add", "path": "/l/-", "value": 2}]) == {"l": [1, 2]}
    assert apply_patch({"l": [1]}, [{"op": "add", "path": "/l/1", "value": 2}]) == {"l": [1, 2]}


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_dash_key_on_object_is_literal_member():
    assert apply_patch({}, [{"op": "add", "path": "/-", "value": 1}]) == {"-": 1}


def test_add_missing_parent_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_array_index_past_end_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 1}])


@pytest.mark.parametrize("bad", ["-1", "01", "+1", "x", "1.0", ""])
def test_add_invalid_array_index_fails(bad):
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1]}, [{"op": "add", "path": "/l/" + bad, "value": 1}])


def test_add_to_scalar_parent_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


# --- remove -----------------------------------------------------------------

def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_array_element():
    assert apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]) == {"l": [1, 3]}


def test_remove_missing_member_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_array_index_out_of_range_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])


def test_remove_dash_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])


def test_remove_root_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_remove_missing_parent_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "remove", "path": "/a/b"}])


# --- replace ----------------------------------------------------------------

def test_replace_object_member():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]) == {"a": 5}


def test_replace_array_element():
    assert apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/0", "value": 7}]) == {"l": [7, 2]}


def test_replace_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_replace_missing_member_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "replace", "path": "/a", "value": 1}])


def test_replace_array_index_out_of_range_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"l": []}, [{"op": "replace", "path": "/l/0", "value": 1}])


def test_replace_dash_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])


# --- move -------------------------------------------------------------------

def test_move_object_member():
    doc = {"a": {"x": 1}, "b": {}}
    assert apply_patch(doc, [{"op": "move", "from": "/a/x", "path": "/b/y"}]) == {"a": {}, "b": {"y": 1}}


def test_move_array_element():
    doc = {"l": [1, 2, 3]}
    assert apply_patch(doc, [{"op": "move", "from": "/l/0", "path": "/l/-"}]) == {"l": [2, 3, 1]}


def test_move_onto_same_path_is_noop():
    doc = {"a": 1}
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}


def test_move_into_own_descendant_fails():
    with pytest.raises(JSONPatchError, match="descendant"):
        apply_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])


def test_move_root_into_descendant_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])


def test_move_missing_source_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


def test_move_missing_from_key_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "move", "path": "/b"}])


# --- copy -------------------------------------------------------------------

def test_copy_object_member():
    assert apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]) == {"a": [1], "b": [1]}


def test_copy_is_deep():
    doc = {"a": {"x": [1]}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    result["b"]["x"].append(2)
    assert result["a"] == {"x": [1]}
    assert doc == {"a": {"x": [1]}}


def test_copy_missing_source_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


def test_copy_into_missing_parent_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "copy", "from": "/a", "path": "/x/y"}])


# --- test -------------------------------------------------------------------

def test_test_passes_on_equal_value():
    doc = {"a": {"b": [1, "x", None]}}
    assert apply_patch(doc, [{"op": "test", "path": "/a", "value": {"b": [1, "x", None]}}]) == doc


def test_test_fails_on_different_value():
    with pytest.raises(JSONPatchError, match="test failed"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_test_missing_path_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "test", "path": "/a", "value": None}])


def test_test_bool_is_not_equal_to_number():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])
    with pytest.raises(JSONPatchError):
        apply_patch({"a": [True]}, [{"op": "test", "path": "/a", "value": [1]}])


def test_test_number_int_and_float_compare_equal():
    assert apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 1.0}]) == {"a": 1}


def test_test_object_key_sets_must_match():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])


def test_test_list_length_must_match():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 2]}])


# --- atomicity and input safety --------------------------------------------

def test_failed_test_rolls_back_earlier_operations():
    doc = {"a": 1, "l": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/l/0"},
        {"op": "replace", "path": "/a", "value": 99},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(JSONPatchError, match="operation 3"):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failure_in_middle_leaves_input_unchanged():
    doc = {"l": [1]}
    with pytest.raises(JSONPatchError):
        apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 2}, {"op": "remove", "path": "/zzz"}])
    assert doc == {"l": [1]}


def test_input_document_not_mutated_on_success():
    doc = {"a": {"b": [1, 2]}}
    snapshot = copy.deepcopy(doc)
    result = apply_patch(doc, [
        {"op": "add", "path": "/a/b/-", "value": 3},
        {"op": "move", "from": "/a/b/0", "path": "/c"},
    ])
    assert doc == snapshot
    assert result == {"a": {"b": [2, 3]}, "c": 1}


def test_patch_value_is_copied_not_aliased():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    result["a"]["x"].append(2)
    assert value == {"x": [1]}


def test_empty_patch_returns_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


# --- escaping ---------------------------------------------------------------

def test_escaped_keys_are_addressed():
    doc = {"a/b": 1, "m~n": 2}
    assert apply_patch(doc, [{"op": "test", "path": "/a~1b", "value": 1}]) == doc
    assert apply_patch(doc, [{"op": "test", "path": "/m~0n", "value": 2}]) == doc
    result = apply_patch(doc, [{"op": "replace", "path": "/a~1b", "value": 5}])
    assert result == {"a/b": 5, "m~n": 2}


def test_escaped_key_add_and_remove():
    result = apply_patch({}, [{"op": "add", "path": "/~01", "value": 1}])
    assert result == {"~1": 1}
    assert apply_patch(result, [{"op": "remove", "path": "/~01"}]) == {}


def test_invalid_escape_in_path_fails():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a~2", "value": 1}])


# --- envelope and edge errors ----------------------------------------------

def test_patch_must_be_list():
    with pytest.raises(JSONPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_operation_must_be_object():
    with pytest.raises(JSONPatchError):
        apply_patch({}, ["add"])


@pytest.mark.parametrize("op", [None, "", "ADD", "merge", 1, ["add"]])
def test_unknown_operation_fails(op):
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": op, "path": "", "value": 1}])


def test_path_must_be_string():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "add", "path": None, "value": 1}])


@pytest.mark.parametrize("op", ["add", "replace", "test"])
def test_value_required(op):
    with pytest.raises(JSONPatchError, match="requires 'value'"):
        apply_patch({"a": 1}, [{"op": op, "path": "/a"}])


@pytest.mark.parametrize("op", ["move", "copy"])
def test_from_must_be_string(op):
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": op, "path": "/b", "from": 1}])


def test_pointer_without_leading_slash_fails_in_operation():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


def test_error_is_value_error_subclass():
    assert issubclass(JSONPatchError, ValueError)
