"""Unit tests for the RFC 6902 / RFC 6901 engine."""

from __future__ import annotations

import copy

import pytest

from repo_ready.json_patch_engine_d26o7b_188 import (
    JSONPatchError,
    JSONPointerError,
    apply_patch,
    escape_token,
    json_equal,
    parse_pointer,
    unescape_token,
)


# --- C1: RFC 6901 pointers -------------------------------------------------

def test_unescape_tilde1_is_slash():
    assert unescape_token("a~1b") == "a/b"


def test_unescape_tilde0_is_tilde():
    assert unescape_token("m~0n") == "m~n"


def test_unescape_order_tilde1_before_tilde0():
    # "~01" must decode to "~1" (not "/"), so ~0 must not be re-read as part of ~1.
    assert unescape_token("~01") == "~1"


def test_escape_round_trip():
    raw = "a/b~c~1/"
    assert unescape_token(escape_token(raw)) == raw


def test_parse_pointer_root_and_tokens():
    assert parse_pointer("") == []
    assert parse_pointer("/a/0/c~1d") == ["a", "0", "c/d"]


def test_pointer_without_leading_slash_rejected():
    with pytest.raises(JSONPointerError):
        parse_pointer("a/b")


def test_invalid_tilde_escape_rejected():
    with pytest.raises(JSONPointerError):
        unescape_token("bad~2")
    with pytest.raises(JSONPointerError):
        unescape_token("trailing~")


def test_traversal_over_dict_and_list_escaped_keys():
    doc = {"a/b": {"m~n": [10, 20]}}
    out = apply_patch(doc, [{"op": "test", "path": "/a~1b/m~0n/1", "value": 20}])
    assert out == doc


def test_apply_does_not_mutate_input():
    doc = {"a": [1, {"b": 2}]}
    patch = [
        {"op": "add", "path": "/a/1/c", "value": [3]},
        {"op": "remove", "path": "/a/0"},
        {"op": "replace", "path": "/a/0/b", "value": 9},
    ]
    snapshot_doc = copy.deepcopy(doc)
    snapshot_patch = copy.deepcopy(patch)
    result = apply_patch(doc, patch)
    assert doc == snapshot_doc
    assert patch == snapshot_patch
    assert result == {"a": [{"b": 9, "c": [3]}]}


def test_added_value_is_copied_not_aliased():
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/k", "value": value}])
    result["k"]["x"].append(2)
    assert value == {"x": [1]}


# --- C2: the six operations ------------------------------------------------

def test_add_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_overwrites_existing_object_member():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 5}]) == {"a": 5}


def test_add_list_insert_middle_and_end_and_dash():
    assert apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2, 3]
    assert apply_patch([1, 2], [{"op": "add", "path": "/2", "value": 3}]) == [1, 2, 3]
    assert apply_patch([1, 2], [{"op": "add", "path": "/-", "value": 3}]) == [1, 2, 3]


def test_add_root_replaces_document():
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_remove_object_and_list_member():
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]


def test_replace_object_and_list_member():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]) == {"a": 2}
    assert apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]) == [9, 2]


def test_replace_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_move_object_member():
    assert apply_patch({"a": {"x": 1}, "b": {}}, [
        {"op": "move", "from": "/a/x", "path": "/b/y"},
    ]) == {"a": {}, "b": {"y": 1}}


def test_move_list_element():
    assert apply_patch({"l": [1, 2, 3]}, [
        {"op": "move", "from": "/l/0", "path": "/l/-"},
    ]) == {"l": [2, 3, 1]}


def test_move_to_same_location_is_noop():
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]) == {"a": 1}


def test_copy_object_and_list_member():
    assert apply_patch({"a": [1]}, [{"op": "copy", "from": "/a", "path": "/b"}]) == {
        "a": [1],
        "b": [1],
    }
    assert apply_patch([1, 2], [{"op": "copy", "from": "/0", "path": "/-"}]) == [1, 2, 1]


def test_copy_is_deep():
    out = apply_patch({"a": {"n": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
    out["b"]["n"].append(2)
    assert out["a"] == {"n": [1]}


def test_test_op_passes_on_equal_value():
    doc = {"a": [1, {"b": None}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": None}]}]) == doc


def test_test_op_distinguishes_bool_from_int():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])


def test_json_equal_strictness():
    assert json_equal(1, 1.0)
    assert not json_equal(True, 1)
    assert not json_equal({"a": 1}, {"a": 1, "b": 2})
    assert not json_equal([1], [1, 2])


# --- C2: atomic rollback ---------------------------------------------------

def test_failed_test_op_rolls_back_earlier_operations():
    doc = {"a": 1, "list": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a", "value": 99},
        {"op": "add", "path": "/list/-", "value": 3},
        {"op": "remove", "path": "/list/0"},
        {"op": "test", "path": "/a", "value": 1},  # fails: a is 1 in input, 99 by now
    ]
    with pytest.raises(JSONPatchError) as info:
        apply_patch(doc, patch)
    assert info.value.index == 3
    assert doc == snapshot


def test_failed_test_op_reports_index_and_no_result():
    with pytest.raises(JSONPatchError, match="operation 0"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_failure_in_middle_of_move_leaves_input_intact():
    doc = {"a": [1], "b": {}}
    snapshot = copy.deepcopy(doc)
    with pytest.raises(JSONPatchError):
        apply_patch(doc, [
            {"op": "move", "from": "/a/0", "path": "/b/x"},
            {"op": "remove", "path": "/missing"},
        ])
    assert doc == snapshot


def test_failed_operation_does_not_leak_partial_state_into_retry():
    doc = {"a": 1}
    with pytest.raises(JSONPatchError):
        apply_patch(doc, [
            {"op": "add", "path": "/b", "value": 2},
            {"op": "remove", "path": "/nope"},
        ])
    assert apply_patch(doc, [{"op": "add", "path": "/c", "value": 3}]) == {"a": 1, "c": 3}


# --- C3: invalid indices, missing parents, prefix moves --------------------

@pytest.mark.parametrize("token", ["01", "-1", "1.5", "x", ""])
def test_invalid_array_index_rejected_on_read(token):
    with pytest.raises(JSONPatchError):
        apply_patch({"l": [1, 2]}, [{"op": "test", "path": f"/l/{token}", "value": 1}])


def test_array_index_out_of_range_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch([1, 2], [{"op": "replace", "path": "/2", "value": 0}])
    with pytest.raises(JSONPatchError):
        apply_patch([1, 2], [{"op": "remove", "path": "/2"}])
    with pytest.raises(JSONPatchError):
        apply_patch([1, 2], [{"op": "add", "path": "/3", "value": 0}])


def test_dash_index_rejected_for_remove_replace_and_test():
    with pytest.raises(JSONPatchError):
        apply_patch([1], [{"op": "remove", "path": "/-"}])
    with pytest.raises(JSONPatchError):
        apply_patch([1], [{"op": "replace", "path": "/-", "value": 0}])
    with pytest.raises(JSONPatchError):
        apply_patch([1], [{"op": "test", "path": "/-", "value": 1}])


def test_missing_parent_rejected_for_add():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_missing_parent_rejected_for_replace_remove_copy_move():
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "replace", "path": "/a/b", "value": 1}])
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "remove", "path": "/a/b"}])
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "copy", "from": "/a/b", "path": "/c"}])
    with pytest.raises(JSONPatchError):
        apply_patch({}, [{"op": "move", "from": "/a/b", "path": "/c"}])


def test_traversal_into_scalar_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])


def test_remove_missing_key_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_move_prefix_into_own_descendant_rejected():
    doc = {"a": {"b": 1}}
    with pytest.raises(JSONPatchError, match="descendant"):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    assert doc == {"a": {"b": 1}}


def test_move_root_into_document_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "move", "from": "", "path": "/x"}])


def test_remove_root_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


# --- C4: malformed patches and edge errors ---------------------------------

def test_patch_must_be_a_list_of_objects():
    with pytest.raises(JSONPatchError):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})
    with pytest.raises(JSONPatchError):
        apply_patch({}, ["add"])


@pytest.mark.parametrize(
    "op",
    [
        {"path": "/a", "value": 1},
        {"op": "bogus", "path": "/a", "value": 1},
        {"op": "add", "value": 1},
        {"op": "add", "path": 3, "value": 1},
        {"op": "add", "path": "/a"},
        {"op": "test", "path": "/a"},
        {"op": "copy", "path": "/a"},
        {"op": "move", "path": "/a"},
        {"op": "move", "from": 1, "path": "/a"},
    ],
)
def test_malformed_operations_rejected(op):
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [op])


def test_pointer_missing_leading_slash_rejected_in_patch():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "a"}])


def test_invalid_escape_in_patch_path_rejected():
    with pytest.raises(JSONPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/a~2"}])


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    out = apply_patch(doc, [])
    assert out == doc
    assert out is not doc
    out["a"].append(2)
    assert doc == {"a": [1]}


def test_error_index_points_at_failing_operation():
    with pytest.raises(JSONPatchError) as info:
        apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/zzz"},
        ])
    assert info.value.index == 1
