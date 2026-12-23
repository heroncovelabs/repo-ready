"""Tests for the RFC 6902 / RFC 6901 JSON Patch applier."""

from __future__ import annotations

import copy

import pytest

from repo_ready.json_pointer_patch_applier_c23p1 import (
    SUPPORTED_OPERATIONS,
    JsonPatchError,
    JsonPatchTestFailure,
    apply_patch,
    parse_pointer,
    unescape_token,
)


# --- unescape_token / parse_pointer -------------------------------------------------


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("plain", "plain"),
        ("a~0b", "a~b"),
        ("a~1b", "a/b"),
        ("~01", "~1"),
        ("~10", "/0"),
        ("~0~1", "~/"),
        ("", ""),
    ],
)
def test_unescape_token_decodes_escapes_in_rfc_order(token: str, expected: str) -> None:
    assert unescape_token(token) == expected


@pytest.mark.parametrize("token", ["~", "~2", "a~", "~a", "x~~1"])
def test_unescape_token_rejects_invalid_tilde(token: str) -> None:
    with pytest.raises(JsonPatchError, match="invalid '~' escape"):
        unescape_token(token)


def test_unescape_token_rejects_non_string() -> None:
    with pytest.raises(JsonPatchError, match="must be a string"):
        unescape_token(1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("pointer", "expected"),
    [
        ("", []),
        ("/", [""]),
        ("/a", ["a"]),
        ("/a/b/0", ["a", "b", "0"]),
        ("/a~1b/c~0d", ["a/b", "c~d"]),
        ("//", ["", ""]),
    ],
)
def test_parse_pointer_splits_and_unescapes(pointer: str, expected: list[str]) -> None:
    assert parse_pointer(pointer) == expected


@pytest.mark.parametrize("pointer", ["a", "a/b", "#/a", " /a"])
def test_parse_pointer_requires_leading_slash(pointer: str) -> None:
    with pytest.raises(JsonPatchError, match="must be empty or start with '/'"):
        parse_pointer(pointer)


def test_parse_pointer_rejects_non_string() -> None:
    with pytest.raises(JsonPatchError, match="pointer must be a string"):
        parse_pointer(None)  # type: ignore[arg-type]


def test_parse_pointer_propagates_bad_escape() -> None:
    with pytest.raises(JsonPatchError, match="invalid '~' escape"):
        parse_pointer("/a~2")


def test_supported_operations_are_the_four_rfc_ops() -> None:
    assert SUPPORTED_OPERATIONS == frozenset({"add", "remove", "replace", "test"})


# --- add ----------------------------------------------------------------------------


def test_add_new_object_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}


def test_add_replaces_existing_object_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_inserts_into_array_at_index() -> None:
    assert apply_patch([1, 3], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2, 3]


def test_add_appends_with_dash() -> None:
    assert apply_patch([1], [{"op": "add", "path": "/-", "value": 2}]) == [1, 2]


def test_add_at_array_length_appends() -> None:
    assert apply_patch([1], [{"op": "add", "path": "/1", "value": 2}]) == [1, 2]


def test_add_into_empty_array_at_zero() -> None:
    assert apply_patch([], [{"op": "add", "path": "/0", "value": "x"}]) == ["x"]


def test_add_root_replaces_whole_document() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_creates_nothing_implicitly_for_missing_parent() -> None:
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_add_index_past_end_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1], [{"op": "add", "path": "/2", "value": 2}])


def test_add_into_scalar_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="cannot add into int"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 2}])


def test_add_into_scalar_root_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="cannot add into int"):
        apply_patch(5, [{"op": "add", "path": "/x", "value": 2}])


def test_add_handles_escaped_key() -> None:
    result = apply_patch({}, [{"op": "add", "path": "/a~1b~0c", "value": 1}])
    assert result == {"a/b~c": 1}


# --- remove -------------------------------------------------------------------------


def test_remove_object_member() -> None:
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}


def test_remove_array_element_shifts_rest() -> None:
    assert apply_patch([1, 2, 3], [{"op": "remove", "path": "/1"}]) == [1, 3]


def test_remove_missing_member_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="member 'x' does not exist"):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/x"}])


def test_remove_array_index_out_of_range_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1], [{"op": "remove", "path": "/1"}])


def test_remove_dash_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="only valid for 'add'"):
        apply_patch([1], [{"op": "remove", "path": "/-"}])


def test_remove_root_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="whole document"):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_remove_from_scalar_parent_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="cannot remove from int"):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/a/b"}])


def test_remove_ignores_value_key() -> None:
    assert apply_patch({"a": 1}, [{"op": "remove", "path": "/a", "value": 99}]) == {}


# --- replace ------------------------------------------------------------------------


def test_replace_object_member() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]) == {"a": 5}


def test_replace_array_element() -> None:
    assert apply_patch([1, 2], [{"op": "replace", "path": "/0", "value": 0}]) == [0, 2]


def test_replace_root() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "new"}]) == "new"


def test_replace_missing_member_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="member 'b' does not exist"):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])


def test_replace_array_dash_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="only valid for 'add'"):
        apply_patch([1], [{"op": "replace", "path": "/-", "value": 1}])


def test_replace_array_out_of_range_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="out of range"):
        apply_patch([1], [{"op": "replace", "path": "/3", "value": 1}])


def test_replace_inside_scalar_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="cannot replace inside int"):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/a/b", "value": 1}])


# --- test ---------------------------------------------------------------------------


def test_test_passes_and_returns_document_unchanged() -> None:
    doc = {"a": [1, {"b": "x"}]}
    assert apply_patch(doc, [{"op": "test", "path": "/a/1/b", "value": "x"}]) == doc


def test_test_root_pointer_compares_whole_document() -> None:
    assert apply_patch([1, 2], [{"op": "test", "path": "", "value": [1, 2]}]) == [1, 2]


def test_test_mismatch_raises_test_failure() -> None:
    with pytest.raises(JsonPatchTestFailure, match="value does not match"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_test_failure_is_a_json_patch_error() -> None:
    with pytest.raises(JsonPatchError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])


def test_test_missing_path_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="does not exist"):
        apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [
        (True, 1, False),
        (1, True, False),
        (False, 0, False),
        (1, 1.0, True),
        (True, True, True),
        ([1], [1], True),
        ([1], [1, 1], False),
        ({"a": 1}, {"a": 1.0}, True),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([1, 2], [2, 1], False),
        ([1], [1, 2], False),
        ({"a": None}, {"a": None}, True),
        ({"a": []}, {"a": 0}, False),
        ("1", 1, False),
    ],
)
def test_test_uses_json_equality(actual: object, expected: object, matches: bool) -> None:
    doc = {"v": actual}
    op = {"op": "test", "path": "/v", "value": expected}
    if matches:
        assert apply_patch(doc, [op]) == doc
    else:
        with pytest.raises(JsonPatchTestFailure):
            apply_patch(doc, [op])


# --- apply_patch: sequencing, immutability, validation -----------------------------


def test_operations_apply_in_order() -> None:
    patch = [
        {"op": "add", "path": "/list", "value": []},
        {"op": "add", "path": "/list/-", "value": "a"},
        {"op": "replace", "path": "/list/0", "value": "b"},
        {"op": "test", "path": "/list/0", "value": "b"},
        {"op": "remove", "path": "/list/0"},
    ]
    assert apply_patch({}, patch) == {"list": []}


def test_empty_patch_returns_copy_equal_to_input() -> None:
    doc = {"a": [1, 2]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_tuple_patch_is_accepted() -> None:
    assert apply_patch({}, ({"op": "add", "path": "/a", "value": 1},)) == {"a": 1}


def test_input_document_is_not_mutated() -> None:
    doc = {"a": {"b": [1, 2]}}
    snapshot = copy.deepcopy(doc)
    apply_patch(doc, [{"op": "add", "path": "/a/b/-", "value": 3}, {"op": "remove", "path": "/a/b/0"}])
    assert doc == snapshot


def test_patch_list_is_not_mutated() -> None:
    patch = [{"op": "add", "path": "/a", "value": {"x": [1]}}]
    snapshot = copy.deepcopy(patch)
    apply_patch({}, patch)
    assert patch == snapshot


def test_patch_value_is_copied_not_aliased() -> None:
    value = {"x": [1]}
    result = apply_patch({}, [{"op": "add", "path": "/a", "value": value}])
    result["a"]["x"].append(2)
    assert value == {"x": [1]}


def test_failed_patch_raises_and_does_not_return_partial_result() -> None:
    doc = {"a": 1}
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "remove", "path": "/missing"},
    ]
    with pytest.raises(JsonPatchError, match="^operation 1:"):
        apply_patch(doc, patch)
    assert doc == {"a": 1}


def test_error_message_names_failing_operation_index() -> None:
    with pytest.raises(JsonPatchError, match="^operation 2: unsupported operation 'move'"):
        apply_patch({}, [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "add", "path": "/b", "value": 1},
            {"op": "move", "path": "/c", "from": "/a"},
        ])


def test_error_type_is_preserved_for_test_failure_with_index() -> None:
    with pytest.raises(JsonPatchTestFailure, match="^operation 0: "):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 0}])


def test_patch_must_be_list_or_tuple() -> None:
    with pytest.raises(JsonPatchError, match="patch must be a list"):
        apply_patch({}, {"op": "add", "path": "/a", "value": 1})  # type: ignore[arg-type]


def test_patch_string_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="patch must be a list"):
        apply_patch({}, "add")  # type: ignore[arg-type]


def test_operation_must_be_mapping() -> None:
    with pytest.raises(JsonPatchError, match="operation must be an object, got str"):
        apply_patch({}, ["add"])  # type: ignore[list-item]


@pytest.mark.parametrize("op", [None, 1, "move", "copy", "ADD", ""])
def test_unknown_or_non_string_op_is_rejected(op: object) -> None:
    with pytest.raises(JsonPatchError, match="unsupported operation"):
        apply_patch({}, [{"op": op, "path": "", "value": 1}])


def test_missing_op_key_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="unsupported operation None"):
        apply_patch({}, [{"path": "", "value": 1}])


def test_missing_path_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="requires 'path'"):
        apply_patch({}, [{"op": "add", "value": 1}])


def test_non_string_path_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="pointer must be a string"):
        apply_patch({}, [{"op": "add", "path": 3, "value": 1}])


@pytest.mark.parametrize("op", ["add", "replace", "test"])
def test_value_required_for_add_replace_test(op: str) -> None:
    with pytest.raises(JsonPatchError, match="requires 'value'"):
        apply_patch({"a": 1}, [{"op": op, "path": "/a"}])


def test_value_none_is_a_legitimate_value() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": None}]) == {"a": None}


@pytest.mark.parametrize("token", ["01", "-1", "1.0", "+1", " 1", "x", "", "1a"])
def test_invalid_array_index_is_rejected(token: str) -> None:
    with pytest.raises(JsonPatchError, match="invalid array index"):
        apply_patch([1, 2], [{"op": "replace", "path": f"/{token}", "value": 0}])


def test_zero_is_a_valid_array_index() -> None:
    assert apply_patch([1], [{"op": "replace", "path": "/0", "value": 0}]) == [0]


def test_read_through_array_index_with_leading_zero_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="invalid array index '00'"):
        apply_patch({"a": [[1]]}, [{"op": "test", "path": "/a/00/0", "value": 1}])


def test_nested_path_with_escaped_keys() -> None:
    doc = {"a/b": {"c~d": [1, 2]}}
    result = apply_patch(doc, [{"op": "replace", "path": "/a~1b/c~0d/1", "value": 9}])
    assert result == {"a/b": {"c~d": [1, 9]}}


def test_empty_string_key_is_addressable() -> None:
    assert apply_patch({"": 1}, [{"op": "replace", "path": "/", "value": 2}]) == {"": 2}


def test_read_through_list_with_key_token_is_rejected() -> None:
    with pytest.raises(JsonPatchError, match="invalid array index 'x'"):
        apply_patch({"a": [1]}, [{"op": "test", "path": "/a/x", "value": 1}])


def test_deep_structure_round_trip_is_deterministic() -> None:
    doc = {"b": [{"x": 1}], "a": {"k": "v"}}
    patch = [
        {"op": "add", "path": "/b/0/y", "value": [True, None]},
        {"op": "remove", "path": "/a/k"},
        {"op": "replace", "path": "/b/0/x", "value": 2},
    ]
    first = apply_patch(doc, patch)
    second = apply_patch(doc, patch)
    assert first == second == {"b": [{"x": 2, "y": [True, None]}], "a": {}}
