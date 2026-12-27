import copy

import pytest

from repo_ready.json_patch_engine_d27n2_051 import (
    JsonPatchError,
    JsonPointerError,
    apply_patch,
    escape_token,
    parse_pointer,
    resolve_pointer,
    unescape_token,
)


# C1: JSON Pointer unescaping and traversal


def test_unescape_tilde_one_to_slash():
    assert unescape_token("a~1b") == "a/b"


def test_unescape_tilde_zero_to_tilde():
    assert unescape_token("m~0n") == "m~n"


def test_unescape_order_tilde_one_before_tilde_zero():
    # "~01" must decode to "~1", not "/"
    assert unescape_token("~01") == "~1"


def test_escape_round_trip():
    raw = "a/b~c~1d"
    assert unescape_token(escape_token(raw)) == raw


def test_invalid_escape_rejected():
    with pytest.raises(JsonPointerError):
        unescape_token("a~2b")


def test_trailing_tilde_rejected():
    with pytest.raises(JsonPointerError):
        unescape_token("abc~")


def test_pointer_must_start_with_slash():
    with pytest.raises(JsonPointerError):
        parse_pointer("a/b")


def test_root_pointer_is_empty_tokens():
    assert parse_pointer("") == []


def test_resolve_traverses_dicts_and_lists():
    doc = {"a": [{"b": 7}], "x/y": {"~": 3}}
    assert resolve_pointer(doc, "/a/0/b") == 7
    assert resolve_pointer(doc, "/x~1y/~0") == 3


def test_resolve_root_returns_document():
    doc = {"a": 1}
    assert resolve_pointer(doc, "") is doc


def test_resolve_missing_key_raises():
    with pytest.raises(JsonPointerError):
        resolve_pointer({"a": 1}, "/b")


def test_traverse_into_scalar_raises():
    with pytest.raises(JsonPointerError):
        resolve_pointer({"a": 1}, "/a/b")


def test_apply_does_not_mutate_input():
    doc = {"a": [1, {"b": 2}]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/a/1/c", "value": [9]},
        {"op": "remove", "path": "/a/0"},
        {"op": "replace", "path": "/a/0/b", "value": 5},
    ]
    result = apply_patch(doc, patch)
    assert doc == snapshot
    assert result == {"a": [{"b": 5, "c": [9]}]}


def test_result_does_not_share_value_with_input_or_patch():
    doc = {}
    value = {"deep": [1]}
    patch = [{"op": "add", "path": "/x", "value": value}]
    result = apply_patch(doc, patch)
    value["deep"].append(2)
    result["x"]["deep"].append(3)
    assert patch[0]["value"] == {"deep": [1, 2]}
    assert doc == {}


# C2: all six operations


def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_overwrites_existing_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 2}]) == {"a": 2}


def test_add_array_insert_at_index():
    assert apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2, 3]


def test_add_array_dash_appends():
    assert apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]) == [1, 2]


def test_add_array_at_length_allowed():
    assert apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2]


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_array_element():
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]


def test_remove_missing_member_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_root_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_replace_object_member():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 9}]) == {"a": 9}


def test_replace_array_element():
    assert apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]) == [9, 2]


def test_replace_missing_member_fails():
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 9}])


def test_replace_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_move_object_member():
    doc = {"a": {"v": 1}, "b": {}}
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/b/c"}]) == {"b": {"c": {"v": 1}}}


def test_move_array_element():
    assert apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}]) == [2, 3, 1]


def test_move_onto_same_path_is_noop():
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}


def test_move_missing_source_fails():
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "move", "from": "/b", "path": "/c"}])


def test_copy_object_member_is_independent():
    result = apply_patch({"a": {"v": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert result == {"a": {"v": [1]}, "b": {"v": [1]}}
    result["b"]["v"].append(2)
    assert result["a"] == {"v": [1]}


def test_copy_array_element():
    assert apply_patch([1, 2], [{"op": "copy", "from": "/0", "path": "/-"}]) == [1, 2, 1]


def test_copy_missing_source_fails():
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "copy", "from": "/b", "path": "/c"}])


def test_test_op_success_leaves_document_unchanged():
    doc = {"a": [1, {"b": "x"}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]) == doc


def test_test_op_equality_is_structural():
    doc = {"a": {"k": [1, 2]}}
    assert apply_patch(doc, [{"op": "test", "path": "/a", "value": {"k": [1, 2]}}]) == doc


def test_test_op_distinguishes_bool_from_int():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])


def test_test_op_mismatch_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


# C3: invalid indices, missing parents, move into own descendant


@pytest.mark.parametrize("token", ["01", "-1", "1.0", "a", "", " 1", "+1"])
def test_invalid_array_index_rejected(token):
    with pytest.raises(JsonPointerError):
        apply_patch([1, 2], [{"op": "replace", "path": "/" + token, "value": 0}])


def test_array_index_with_trailing_newline_rejected():
    # match() with "$" would accept "1\n"; fullmatch() must not.
    with pytest.raises(JsonPointerError):
        resolve_pointer([1, 2], "/1\n")


def test_array_index_with_trailing_newline_rejected_for_add():
    with pytest.raises(JsonPointerError):
        apply_patch([1, 2], [{"op": "add", "path": "/1\n", "value": 0}])


def test_array_index_out_of_range_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch([1, 2], [{"op": "replace", "path": "/2", "value": 0}])


def test_array_add_beyond_end_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])


def test_array_remove_out_of_range_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "remove", "path": "/1"}])


def test_dash_not_valid_for_replace_or_remove():
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "remove", "path": "/-"}])


def test_missing_parent_add_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_into_scalar_rejected():
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_move_prefix_into_own_descendant_rejected():
    doc = {"a": {"b": {}}}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])


def test_copy_prefix_into_own_descendant_copies_pre_operation_value():
    # RFC 6902 only forbids move into a descendant; copy snapshots the source first.
    doc = {"a": {"b": {}}}
    result = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/a/x"}])
    assert result == {"a": {"b": {}, "x": {"b": {}}}}


def test_move_sibling_with_shared_string_prefix_allowed():
    doc = {"a": 1, "ab": {}}
    assert apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/c"}]) == {"ab": {"c": 1}}


def test_malformed_operation_rejected():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "frobnicate", "path": "/a"}])
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "add", "path": "/a"}])  # missing value
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "move", "path": "/a"}])  # missing from
    with pytest.raises(JsonPatchError):
        apply_patch({}, ["not-an-object"])
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add"})


# C4: atomic rollback and edge errors


def test_failed_test_op_rolls_back_earlier_ops():
    doc = {"a": 1, "b": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/c", "value": 3},
        {"op": "remove", "path": "/b/0"},
        {"op": "test", "path": "/a", "value": 999},
        {"op": "replace", "path": "/a", "value": 0},
    ]
    with pytest.raises(JsonPatchError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_later_op_rolls_back_move():
    doc = {"a": 1}
    with pytest.raises(JsonPatchError):
        apply_patch(
            doc,
            [
                {"op": "move", "from": "/a", "path": "/b"},
                {"op": "remove", "path": "/missing"},
            ],
        )
    assert doc == {"a": 1}


def test_failed_patch_returns_no_partial_result():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": []}, [{"op": "add", "path": "/a/0", "value": 1}, {"op": "test", "path": "/a", "value": 1}])


def test_patch_must_be_list():
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})


def test_path_must_be_string():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "add", "path": 1, "value": 1}])


def test_from_must_be_string():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "copy", "from": None, "path": "/a"}])


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_json_pointer_error_is_json_patch_error():
    assert issubclass(JsonPointerError, JsonPatchError)
