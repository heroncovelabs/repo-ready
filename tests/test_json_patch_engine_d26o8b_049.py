"""Unit tests for repo_ready.json_patch_engine_d26o8b_049."""

from __future__ import annotations

import copy

import pytest

from repo_ready.json_patch_engine_d26o8b_049 import (
    JsonPatchError,
    JsonPatchTestError,
    JsonPointerError,
    apply_patch,
    get_pointer,
    parse_pointer,
)


# --- JSON Pointer ---------------------------------------------------------


def test_parse_pointer_empty_is_root() -> None:
    assert parse_pointer("") == []


def test_parse_pointer_unescapes_tilde_and_slash() -> None:
    assert parse_pointer("/a~1b") == ["a/b"]
    assert parse_pointer("/m~0n") == ["m~n"]
    # RFC 6901: "~01" is "~1", not "/"
    assert parse_pointer("/~01") == ["~1"]


def test_parse_pointer_empty_token() -> None:
    assert parse_pointer("/") == [""]
    assert parse_pointer("//") == ["", ""]


@pytest.mark.parametrize("pointer", ["a", "/a~2", "/a~", "~", "x/y"])
def test_parse_pointer_rejects_malformed(pointer: str) -> None:
    with pytest.raises(JsonPointerError):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string() -> None:
    with pytest.raises(JsonPointerError):
        parse_pointer(None)  # type: ignore[arg-type]


def test_get_pointer_traverses_dicts_and_lists() -> None:
    doc = {"a": [{"b/c": 1}, {"d~e": [10, 20]}]}
    assert get_pointer(doc, "") is doc
    assert get_pointer(doc, "/a/0/b~1c") == 1
    assert get_pointer(doc, "/a/1/d~0e/1") == 20


@pytest.mark.parametrize(
    "pointer",
    ["/missing", "/a/-", "/a/01", "/a/5", "/a/x", "/a/0/b/c"],
)
def test_get_pointer_errors(pointer: str) -> None:
    doc = {"a": [1, 2]}
    with pytest.raises(JsonPointerError):
        get_pointer(doc, pointer)


# --- add ------------------------------------------------------------------


def test_add_dict_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {
        "a": 1,
        "b": 2,
    }


def test_add_replaces_existing_dict_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_list_inserts_at_index() -> None:
    out = apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}])
    assert out == [1, 2, 3]


def test_add_list_dash_appends() -> None:
    out = apply_patch([1], [{"op": "add", "path": "/-", "value": 2}])
    assert out == [1, 2]


def test_add_list_at_length_is_allowed() -> None:
    assert apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2]


def test_add_root_replaces_document() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_index_beyond_length_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])


@pytest.mark.parametrize("index", ["-1", "01", "1.5", "x"])
def test_add_invalid_array_index_rejected(index: str) -> None:
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "add", "path": f"/{index}", "value": 2}])


def test_add_missing_parent_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_under_scalar_parent_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_requires_value() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "add", "path": "/a"}])


# --- remove ---------------------------------------------------------------


def test_remove_dict_member() -> None:
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_list_element() -> None:
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]


def test_remove_missing_member_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_list_out_of_range_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "remove", "path": "/1"}])


def test_remove_dash_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "remove", "path": "/-"}])


def test_remove_root_rejected() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


# --- replace --------------------------------------------------------------


def test_replace_dict_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]) == {
        "a": 5
    }


def test_replace_list_element() -> None:
    assert apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 9}]) == [9, 2]


def test_replace_root() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_replace_missing_target_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])


def test_replace_list_out_of_range_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch([1], [{"op": "replace", "path": "/1", "value": 1}])


# --- move -----------------------------------------------------------------


def test_move_dict_member() -> None:
    out = apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/b"}])
    assert out == {"b": 1}


def test_move_list_element_to_other_index() -> None:
    out = apply_patch([1, 2, 3], [{"op": "move", "from": "/0", "path": "/2"}])
    assert out == [2, 3, 1]


def test_move_into_own_descendant_rejected() -> None:
    doc = {"a": {"b": 1}}
    with pytest.raises(JsonPatchError):
        apply_patch(doc, [{"op": "move", "from": "/a", "path": "/a/c"}])
    assert doc == {"a": {"b": 1}}


def test_move_to_same_location_is_noop() -> None:
    assert apply_patch({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]) == {
        "a": 1
    }


def test_move_missing_source_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "move", "from": "/a", "path": "/b"}])


def test_move_requires_from() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "move", "path": "/b"}])


# --- copy -----------------------------------------------------------------


def test_copy_creates_independent_value() -> None:
    doc = {"a": {"x": [1]}}
    out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/b"}])
    assert out == {"a": {"x": [1]}, "b": {"x": [1]}}
    out["b"]["x"].append(2)
    assert out["a"] == {"x": [1]}
    assert doc == {"a": {"x": [1]}}


def test_copy_missing_source_rejected() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "copy", "from": "/a", "path": "/b"}])


# --- test -----------------------------------------------------------------


def test_test_passes_on_equal_value() -> None:
    doc = {"a": [1, {"b": "c"}]}
    out = apply_patch(doc, [{"op": "test", "path": "/a", "value": [1, {"b": "c"}]}])
    assert out == doc


def test_test_fails_on_different_value() -> None:
    with pytest.raises(JsonPatchTestError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_test_distinguishes_bool_from_int() -> None:
    with pytest.raises(JsonPatchTestError):
        apply_patch({"a": True}, [{"op": "test", "path": "/a", "value": 1}])
    with pytest.raises(JsonPatchTestError):
        apply_patch({"a": 0}, [{"op": "test", "path": "/a", "value": False}])


def test_test_distinguishes_nested_key_sets() -> None:
    with pytest.raises(JsonPatchTestError):
        apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"y": 1}}])


def test_test_missing_path_is_pointer_error() -> None:
    with pytest.raises(JsonPointerError):
        apply_patch({}, [{"op": "test", "path": "/a", "value": 1}])


# --- atomicity and input safety -------------------------------------------


def test_failed_test_rolls_back_earlier_operations() -> None:
    doc = {"a": 1, "list": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/list/0"},
        {"op": "test", "path": "/a", "value": 999},
        {"op": "add", "path": "/c", "value": 3},
    ]
    with pytest.raises(JsonPatchTestError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_later_operation_leaves_input_untouched() -> None:
    doc = {"a": {"b": [1]}}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "replace", "path": "/a/b/0", "value": {"x": 1}},
        {"op": "move", "from": "/a", "path": "/a/b/c"},
    ]
    with pytest.raises(JsonPatchError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_success_does_not_mutate_input_or_patch() -> None:
    doc = {"a": [1, 2]}
    patch = [
        {"op": "add", "path": "/a/-", "value": {"k": [0]}},
        {"op": "copy", "from": "/a/2", "path": "/b"},
    ]
    patch_snapshot = copy.deepcopy(patch)
    out = apply_patch(doc, patch)
    assert out == {"a": [1, 2, {"k": [0]}], "b": {"k": [0]}}
    assert doc == {"a": [1, 2]}
    assert patch == patch_snapshot


def test_added_value_is_not_aliased_to_patch() -> None:
    value = {"k": 1}
    patch = [{"op": "add", "path": "/a", "value": value}]
    out = apply_patch({}, patch)
    out["a"]["k"] = 2
    assert value == {"k": 1}


def test_empty_patch_returns_copy() -> None:
    doc = {"a": [1]}
    out = apply_patch(doc, [])
    assert out == doc
    assert out is not doc
    assert out["a"] is not doc["a"]


# --- malformed patches ----------------------------------------------------


def test_patch_must_be_list() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, {"op": "add"})  # type: ignore[arg-type]


def test_operation_must_be_object() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, ["add"])  # type: ignore[list-item]


def test_unknown_operation_rejected() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "merge", "path": "/a", "value": 1}])


def test_operation_requires_path() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({}, [{"op": "remove"}])


def test_escaped_key_round_trip() -> None:
    doc: dict = {}
    out = apply_patch(
        doc,
        [
            {"op": "add", "path": "/a~1b", "value": 1},
            {"op": "add", "path": "/m~0n", "value": 2},
        ],
    )
    assert out == {"a/b": 1, "m~n": 2}
    assert apply_patch(out, [{"op": "test", "path": "/a~1b", "value": 1}]) == out
