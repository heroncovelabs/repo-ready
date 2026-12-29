"""Tests for the RFC 6902 JSON Patch subset (variant d29a-193)."""

from __future__ import annotations

import copy
import math

import pytest

from repo_ready.d29a_json_patch_193 import (
    SUPPORTED_OPS,
    InvalidPatchError,
    JsonPatchError,
    PatchApplicationError,
    PatchOperation,
    PatchTestFailedError,
    apply_operations,
    apply_patch,
    parse_patch,
    parse_pointer,
)


# --- pointers -------------------------------------------------------------


def test_parse_pointer_root_and_tokens() -> None:
    assert parse_pointer("") == ()
    assert parse_pointer("/a/0") == ("a", "0")
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a~1b/c~0d") == ("a/b", "c~d")
    assert parse_pointer("/~01") == ("~1",)


@pytest.mark.parametrize("path", ["a", "a/b", " /a", "/a~", "/a~2", "/~"])
def test_parse_pointer_rejects_malformed(path: str) -> None:
    with pytest.raises(InvalidPatchError):
        parse_pointer(path)


def test_parse_pointer_rejects_non_string() -> None:
    with pytest.raises(InvalidPatchError, match="must be a string"):
        parse_pointer(None)  # type: ignore[arg-type]


# --- parse_patch ------------------------------------------------------------


def test_parse_patch_returns_ordered_tuple() -> None:
    ops = parse_patch(
        [
            {"op": "add", "path": "/a", "value": 1},
            {"op": "remove", "path": "/b"},
            {"op": "test", "path": "/a", "value": 1},
        ]
    )
    assert ops == (
        PatchOperation("add", "/a", 1),
        PatchOperation("remove", "/b"),
        PatchOperation("test", "/a", 1),
    )
    assert isinstance(ops, tuple)


def test_parse_patch_empty_list_is_noop() -> None:
    assert parse_patch([]) == ()
    assert apply_patch({"a": 1}, []) == {"a": 1}


@pytest.mark.parametrize("patch", [None, {}, "x", 3, ({"op": "remove", "path": "/a"},)])
def test_parse_patch_rejects_non_list(patch: object) -> None:
    with pytest.raises(InvalidPatchError, match="must be a list"):
        parse_patch(patch)


@pytest.mark.parametrize("record", ["add", None, [], 1])
def test_parse_patch_rejects_non_object_record(record: object) -> None:
    with pytest.raises(InvalidPatchError, match="operation 0: must be an object"):
        parse_patch([record])


@pytest.mark.parametrize(
    "record, message",
    [
        ({"path": "/a", "value": 1}, "missing member 'op'"),
        ({"op": "add", "value": 1}, "missing member 'path'"),
        ({"op": "add", "path": "/a"}, "requires a value"),
        ({"op": "replace", "path": "/a"}, "requires a value"),
        ({"op": "test", "path": "/a"}, "requires a value"),
        ({"op": "move", "path": "/a", "from": "/b"}, "unsupported op 'move'"),
        ({"op": "copy", "path": "/a", "from": "/b"}, "unsupported op 'copy'"),
        ({"op": None, "path": "/a"}, "unsupported op None"),
        ({"op": 1, "path": "/a"}, "unsupported op 1"),
        ({"op": "remove", "path": "/a", "value": 1}, "unexpected member"),
        ({"op": "remove", "path": "/a", "extra": 1}, "unexpected member"),
        ({"op": "add", "path": "a", "value": 1}, "must be empty or start"),
        ({"op": "add", "path": 5, "value": 1}, "must be a string"),
        ({"op": "add", "path": "/a", "value": float("nan")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": float("inf")}, "non-finite"),
        ({"op": "add", "path": "/a", "value": {1: "x"}}, "keys must be strings"),
        ({"op": "add", "path": "/a", "value": {1, 2}}, "unsupported type set"),
        ({"op": "add", "path": "/a", "value": (1, 2)}, "unsupported type tuple"),
    ],
)
def test_parse_patch_rejects_malformed_records(record: dict, message: str) -> None:
    with pytest.raises(InvalidPatchError, match=message):
        parse_patch([record])


def test_parse_patch_reports_index_of_bad_record() -> None:
    with pytest.raises(InvalidPatchError, match="operation 2"):
        parse_patch(
            [
                {"op": "remove", "path": "/a"},
                {"op": "remove", "path": "/b"},
                {"op": "remove"},
            ]
        )


def test_parse_patch_error_is_json_patch_error() -> None:
    with pytest.raises(JsonPatchError):
        parse_patch("nope")
    assert issubclass(InvalidPatchError, ValueError)


# --- PatchOperation -------------------------------------------------------------


def test_patch_operation_direct_construction_is_validated() -> None:
    with pytest.raises(InvalidPatchError, match="unsupported op"):
        PatchOperation("move", "/a", 1)
    with pytest.raises(InvalidPatchError, match="requires a value"):
        PatchOperation("add", "/a")
    with pytest.raises(InvalidPatchError, match="must not have a value"):
        PatchOperation("remove", "/a", None)
    with pytest.raises(InvalidPatchError, match="must be empty or start"):
        PatchOperation("remove", "a")


def test_supported_ops_constant() -> None:
    assert SUPPORTED_OPS == ("add", "remove", "replace", "test")


# --- add ------------------------------------------------------------------------


def test_add_object_member_creates_or_replaces() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {
        "a": 1,
        "b": 2,
    }
    assert apply_patch({"a": 1}, [{"op": "add", "path": "/a", "value": 9}]) == {"a": 9}


def test_add_array_insert_append_and_index() -> None:
    doc = {"l": [1, 2]}
    assert apply_patch(doc, [{"op": "add", "path": "/l/0", "value": 0}]) == {
        "l": [0, 1, 2]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/l/2", "value": 3}]) == {
        "l": [1, 2, 3]
    }
    assert apply_patch(doc, [{"op": "add", "path": "/l/-", "value": 3}]) == {
        "l": [1, 2, 3]
    }


def test_add_empty_path_replaces_root() -> None:
    assert apply_patch({"a": 1}, [{"op": "add", "path": "", "value": [1]}]) == [1]


def test_add_to_array_index_past_end_fails() -> None:
    with pytest.raises(PatchApplicationError, match="out of range"):
        apply_patch({"l": [1]}, [{"op": "add", "path": "/l/2", "value": 0}])


def test_add_missing_parent_fails() -> None:
    with pytest.raises(PatchApplicationError, match="does not exist"):
        apply_patch({}, [{"op": "add", "path": "/a/b", "value": 0}])


def test_add_into_scalar_fails() -> None:
    with pytest.raises(PatchApplicationError, match="not a container"):
        apply_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 0}])


def test_add_leading_zero_index_rejected() -> None:
    with pytest.raises(PatchApplicationError, match="invalid array index"):
        apply_patch({"l": [1]}, [{"op": "add", "path": "/l/01", "value": 0}])


def test_add_dash_in_middle_rejected() -> None:
    with pytest.raises(PatchApplicationError, match="invalid array index"):
        apply_patch({"l": [[1]]}, [{"op": "add", "path": "/l/-/0", "value": 0}])


# --- remove ---------------------------------------------------------------------


def test_remove_object_member_and_array_element() -> None:
    assert apply_patch({"a": 1, "b": 2}, [{"op": "remove", "path": "/a"}]) == {"b": 2}
    assert apply_patch({"l": [1, 2, 3]}, [{"op": "remove", "path": "/l/1"}]) == {
        "l": [1, 3]
    }


def test_remove_missing_member_fails() -> None:
    with pytest.raises(PatchApplicationError, match="does not exist"):
        apply_patch({"a": 1}, [{"op": "remove", "path": "/b"}])


def test_remove_array_out_of_range_fails() -> None:
    with pytest.raises(PatchApplicationError, match="out of range"):
        apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/1"}])


def test_remove_root_fails() -> None:
    with pytest.raises(PatchApplicationError, match="root"):
        apply_patch({"a": 1}, [{"op": "remove", "path": ""}])


def test_remove_dash_fails() -> None:
    with pytest.raises(PatchApplicationError, match="invalid array index"):
        apply_patch({"l": [1]}, [{"op": "remove", "path": "/l/-"}])


# --- replace --------------------------------------------------------------------


def test_replace_object_and_array_members() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "/a", "value": 5}]) == {
        "a": 5
    }
    assert apply_patch({"l": [1, 2]}, [{"op": "replace", "path": "/l/1", "value": 7}]) == {
        "l": [1, 7]
    }


def test_replace_empty_path_replaces_root() -> None:
    assert apply_patch({"a": 1}, [{"op": "replace", "path": "", "value": "x"}]) == "x"


def test_replace_missing_member_fails() -> None:
    with pytest.raises(PatchApplicationError, match="does not exist"):
        apply_patch({"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])


def test_replace_array_index_out_of_range_fails() -> None:
    with pytest.raises(PatchApplicationError, match="out of range"):
        apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/1", "value": 1}])


def test_replace_dash_fails() -> None:
    with pytest.raises(PatchApplicationError, match="invalid array index"):
        apply_patch({"l": [1]}, [{"op": "replace", "path": "/l/-", "value": 1}])


# --- test -----------------------------------------------------------------------


def test_test_passes_on_equal_values() -> None:
    doc = {"a": {"b": [1, "x", None, True]}}
    assert apply_patch(doc, [{"op": "test", "path": "/a", "value": {"b": [1, "x", None, True]}}]) == doc
    assert apply_patch(doc, [{"op": "test", "path": "/a/b/0", "value": 1.0}]) == doc


@pytest.mark.parametrize(
    "expected",
    [True, "1", None, [1], {"x": 1}, 2],
)
def test_test_fails_on_mismatch(expected: object) -> None:
    with pytest.raises(PatchTestFailedError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": expected}])


def test_test_bool_is_not_int() -> None:
    with pytest.raises(PatchTestFailedError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/a", "value": True}])
    with pytest.raises(PatchTestFailedError):
        apply_patch({"a": False}, [{"op": "test", "path": "/a", "value": 0}])


def test_test_dict_key_sets_must_match() -> None:
    with pytest.raises(PatchTestFailedError):
        apply_patch({"a": {"x": 1}}, [{"op": "test", "path": "/a", "value": {"x": 1, "y": 2}}])


def test_test_list_length_must_match() -> None:
    with pytest.raises(PatchTestFailedError):
        apply_patch({"a": [1]}, [{"op": "test", "path": "/a", "value": [1, 1]}])


def test_test_missing_path_is_application_error() -> None:
    with pytest.raises(PatchApplicationError):
        apply_patch({"a": 1}, [{"op": "test", "path": "/b", "value": 1}])


def test_test_failure_is_application_error_subclass() -> None:
    assert issubclass(PatchTestFailedError, PatchApplicationError)
    assert issubclass(PatchApplicationError, JsonPatchError)


# --- atomicity ------------------------------------------------------------------


def test_failure_rolls_back_and_leaves_input_untouched() -> None:
    doc = {"a": 1, "l": [1, 2]}
    snapshot = copy.deepcopy(doc)
    patch = [
        {"op": "add", "path": "/b", "value": 2},
        {"op": "replace", "path": "/l/0", "value": 9},
        {"op": "remove", "path": "/missing"},
    ]
    with pytest.raises(PatchApplicationError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_test_rolls_back() -> None:
    doc = {"a": 1}
    with pytest.raises(PatchTestFailedError):
        apply_patch(
            doc,
            [
                {"op": "replace", "path": "/a", "value": 2},
                {"op": "test", "path": "/a", "value": 1},
            ],
        )
    assert doc == {"a": 1}


def test_result_does_not_alias_input_or_values() -> None:
    doc = {"a": [1]}
    value = {"x": [1]}
    result = apply_patch(doc, [{"op": "add", "path": "/b", "value": value}])
    result["b"]["x"].append(2)
    result["a"].append(3)
    assert doc == {"a": [1]}
    assert value == {"x": [1]}


def test_apply_operations_is_deterministic() -> None:
    ops = parse_patch(
        [
            {"op": "add", "path": "/l/-", "value": 1},
            {"op": "add", "path": "/l/-", "value": 2},
            {"op": "remove", "path": "/l/0"},
        ]
    )
    first = apply_operations({"l": []}, ops)
    second = apply_operations({"l": []}, ops)
    assert first == second == {"l": [2]}


def test_apply_operations_rejects_non_operation_input() -> None:
    with pytest.raises(InvalidPatchError, match="tuple of PatchOperation"):
        apply_operations({}, [PatchOperation("remove", "/a")])  # type: ignore[arg-type]
    with pytest.raises(InvalidPatchError, match="tuple of PatchOperation"):
        apply_operations({}, ({"op": "remove", "path": "/a"},))  # type: ignore[arg-type]


def test_apply_rejects_non_json_document() -> None:
    with pytest.raises(InvalidPatchError, match="document"):
        apply_patch({"a": math.nan}, [])
    with pytest.raises(InvalidPatchError, match="unsupported type"):
        apply_patch({"a": object()}, [])
    with pytest.raises(InvalidPatchError, match="document"):
        apply_patch({1: "a"}, [])


def test_boundary_values_round_trip() -> None:
    big = 2**80
    doc = {"n": 0, "s": "", "l": [], "d": {}}
    result = apply_patch(
        doc,
        [
            {"op": "replace", "path": "/n", "value": -big},
            {"op": "replace", "path": "/s", "value": "é\n"},
            {"op": "add", "path": "/l/-", "value": None},
            {"op": "add", "path": "/d/", "value": 0},
        ],
    )
    assert result == {"n": -big, "s": "é\n", "l": [None], "d": {"": 0}}
