import copy

import pytest

from repo_ready.json_patch_engine_d27n2_138 import (
    JsonPatchError,
    apply_patch,
    parse_pointer,
    resolve_pointer,
)


# --- JSON Pointer ----------------------------------------------------------

def test_parse_pointer_empty_is_root():
    assert parse_pointer("") == []


def test_parse_pointer_unescapes_tilde_sequences():
    assert parse_pointer("/a~1b") == ["a/b"]
    assert parse_pointer("/m~0n") == ["m~n"]
    # ~01 must decode to "~1", not "/": ~0 is decoded in a single pass.
    assert parse_pointer("/~01") == ["~1"]


@pytest.mark.parametrize("bad", ["a", "/a~", "/a~2", "/~"])
def test_parse_pointer_rejects_malformed(bad):
    with pytest.raises(JsonPatchError):
        parse_pointer(bad)


def test_parse_pointer_rejects_non_string():
    with pytest.raises(JsonPatchError):
        parse_pointer(None)


def test_resolve_pointer_over_dict_and_list():
    doc = {"a": [{"b": 1}, {"b": 2}], "c/d": 3}
    assert resolve_pointer(doc, "/a/1/b") == 2
    assert resolve_pointer(doc, "/c~1d") == 3
    assert resolve_pointer(doc, "") is doc


def test_resolve_pointer_errors():
    doc = {"a": [1], "s": "x"}
    with pytest.raises(JsonPatchError):
        resolve_pointer(doc, "/missing")
    with pytest.raises(JsonPatchError):
        resolve_pointer(doc, "/a/5")
    with pytest.raises(JsonPatchError):
        resolve_pointer(doc, "/a/-")
    with pytest.raises(JsonPatchError):
        resolve_pointer(doc, "/s/0")


# --- Operations ------------------------------------------------------------

def test_add_member_and_array_insert():
    doc = {"a": [1, 3]}
    out = apply_patch(doc, [
        {"op": "add", "path": "/b", "value": "x"},
        {"op": "add", "path": "/a/1", "value": 2},
        {"op": "add", "path": "/a/-", "value": 4},
    ])
    assert out == {"a": [1, 2, 3, 4], "b": "x"}


def test_add_null_value_and_root_replacement():
    assert apply_patch({}, [{"op": "add", "path": "/x", "value": None}]) == {"x": None}
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_missing_parent_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_into_scalar_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_array_index_out_of_range_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "add", "path": "/a/3", "value": 0}])


def test_remove_member_and_element():
    doc = {"a": [1, 2, 3], "b": 1}
    out = apply_patch(doc, [
        {"op": "remove", "path": "/b"},
        {"op": "remove", "path": "/a/0"},
    ])
    assert out == {"a": [2, 3]}


def test_remove_missing_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/1"}])


def test_remove_root_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_replace_member_element_and_root():
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 2}]) == {"a": 2}
    assert apply_patch({"a": [1, 2]}, [{"op": "replace", "path": "/a/1", "value": 9}]) == {"a": [1, 9]}
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": 5}]) == 5


def test_replace_missing_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "replace", "path": "/a/-", "value": 2}])


def test_move_member_and_element():
    doc = {"a": {"x": 1}, "b": [1, 2]}
    out = apply_patch(doc, [
        {"op": "move", "from": "/a/x", "path": "/c"},
        {"op": "move", "from": "/b/0", "path": "/b/1"},
    ])
    assert out == {"a": {}, "c": 1, "b": [2, 1]}


def test_move_to_same_location_is_noop():
    doc = {"a": [1, 2]}
    assert apply_patch(doc, [{"op": "move", "from": "/a/0", "path": "/a/0"}]) == doc


def test_move_into_own_descendant_fails():
    doc = {"a": {"b": 1}}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "", "path": "/x"}])


def test_move_prefix_string_is_not_descendant():
    # "/a" is a string prefix of "/ab" but not a path ancestor.
    doc = {"a": 1, "ab": {}}
    out = apply_patch(doc, [{"op": "move", "from": "/a", "path": "/ab/x"}])
    assert out == {"ab": {"x": 1}}


def test_move_missing_source_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


def test_copy_is_deep_and_independent():
    doc = {"a": {"x": [1]}}
    out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert out == {"a": {"x": [1]}, "b": {"x": [1]}}
    out["b"]["x"].append(2)
    assert out["a"]["x"] == [1]


def test_copy_missing_source_fails():
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


def test_test_op_passes_and_fails():
    doc = {"a": [1, {"b": True}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": True}]) == doc
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/a/0", "value": 2}])


def test_test_op_distinguishes_bool_from_int():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])


def test_test_op_compares_nested_structures():
    doc = {"a": {"x": [1, 2]}}
    assert apply_patch(doc, [{"op": "test", "path": "/a", "value": {"x": [1, 2]}}]) == doc
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/a", "value": {"x": [1]}}])
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "test", "path": "/a", "value": {"x": [1, 2], "y": 0}}])


# --- Atomicity and input safety -------------------------------------------

def test_failed_test_op_rolls_back_earlier_ops():
    doc = {"a": 1, "list": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a", "value": 99},
        {"op": "add", "path": "/list/-", "value": 3},
        {"op": "test", "path": "/a", "value": 1},
    ]
    with pytest.raises(JsonPatchError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_later_op_leaves_input_unchanged():
    doc = {"a": {"b": 1}}
    snapshot = copy.deepcopy(doc)
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [
            {"op": "move", "from": "/a/b", "path": "/c"},
            {"op": "remove", "path": "/missing"},
        ])
    assert doc == snapshot


def test_patch_values_are_not_aliased():
    value = {"k": [1]}
    patch = [{"op": "add", "path": "/x", "value": value}]
    out = apply_patch({}, patch)
    out["x"]["k"].append(2)
    assert value == {"k": [1]}
    assert patch[0]["value"] is value


def test_successful_patch_returns_new_object():
    doc = {"a": 1}
    out = apply_patch(doc, [{"op": "replace", "path": "/a", "value": 2}])
    assert out == {"a": 2}
    assert doc == {"a": 1}


# --- Patch validation ------------------------------------------------------

@pytest.mark.parametrize("patch", [
    "not-a-list",
    None,
    [None],
    ["add"],
    [{"path": "/a", "value": 1}],
    [{"op": "frob", "path": "/a"}],
    [{"op": "add", "value": 1}],
    [{"op": "add", "path": "/a"}],
    [{"op": "copy", "path": "/a"}],
    [{"op": "move", "path": "/a"}],
    [{"op": "replace", "path": "/a"}],
    [{"op": "test", "path": "/a"}],
])
def test_invalid_patch_documents_raise(patch):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, patch)


@pytest.mark.parametrize("token", ["01", "-1", "1.5", "x", " 1"])
def test_invalid_array_indices_rejected(token):
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1, 2]}, [{"op": "replace", "path": f"/a/{token}", "value": 0}])


def test_dash_only_valid_for_add():
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "remove", "path": "/a/-"}])
    with pytest.raises(JsonPatchError):
        apply_patch({"a": [1]}, [{"op": "copy", "from": "/a/-", "path": "/b"}])


def test_escaped_keys_round_trip_through_patch():
    doc = {"a/b": {"m~n": 1}}
    out = apply_patch(doc, [
        {"op": "replace", "path": "/a~1b/m~0n", "value": 2},
        {"op": "copy", "from": "/a~1b/m~0n", "path": "/a~1b/c~1d"},
    ])
    assert out == {"a/b": {"m~n": 2, "c/d": 2}}
