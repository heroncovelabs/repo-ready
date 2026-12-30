"""Tests for the RFC 6902 JSON Patch subset (variant d30a-093)."""

from __future__ import annotations

import copy
import math

import pytest

from repo_ready.d30a_json_patch_093 import (
    MAX_DEPTH,
    InvalidDocumentError,
    InvalidPatchError,
    JSONPatchError,
    PatchApplyError,
    PatchOperation,
    PatchTestFailed,
    apply_patch,
    json_equal,
    parse_patch,
    parse_pointer,
    validate_json_value,
)


def _op(op, path, value=None, **extra):
    d = {"op": op, "path": path}
    if op != "remove":
        d["value"] = value
    d.update(extra)
    return d


# ---------------------------------------------------------------- pointers


def test_pointer_root_is_empty_tuple():
    assert parse_pointer("") == ()


def test_pointer_splits_tokens():
    assert parse_pointer("/a/b/0") == ("a", "b", "0")


def test_pointer_unescapes_tilde_one_then_tilde_zero():
    assert parse_pointer("/a~1b") == ("a/b",)
    assert parse_pointer("/m~0n") == ("m~n",)
    assert parse_pointer("/~01") == ("~1",)


def test_pointer_empty_token_is_allowed():
    assert parse_pointer("/") == ("",)


def test_pointer_without_leading_slash_rejected():
    with pytest.raises(InvalidPatchError):
        parse_pointer("a/b")


def test_pointer_invalid_escape_rejected():
    with pytest.raises(InvalidPatchError):
        parse_pointer("/a~2")


def test_pointer_trailing_tilde_rejected():
    with pytest.raises(InvalidPatchError):
        parse_pointer("/a~")


@pytest.mark.parametrize("bad", [None, 1, b"/a", ["/a"], ("/a",)])
def test_pointer_wrong_type_rejected(bad):
    with pytest.raises(InvalidPatchError):
        parse_pointer(bad)


# ---------------------------------------------------------------- add


def test_add_member_to_object():
    assert apply_patch({"a": 1}, [_op("add", "/b", 2)]) == {"a": 1, "b": 2}


def test_add_replaces_existing_object_member():
    assert apply_patch({"a": 1}, [_op("add", "/a", 9)]) == {"a": 9}


def test_add_inserts_into_array_at_index():
    assert apply_patch([1, 3], [_op("add", "/1", 2)]) == [1, 2, 3]


def test_add_at_array_end_index_equal_to_length():
    assert apply_patch([1], [_op("add", "/1", 2)]) == [1, 2]


def test_add_dash_appends_to_array():
    assert apply_patch([1], [_op("add", "/-", 2)]) == [1, 2]


def test_add_to_empty_array_at_zero_and_dash():
    assert apply_patch([], [_op("add", "/0", "x")]) == ["x"]
    assert apply_patch([], [_op("add", "/-", "x")]) == ["x"]


def test_add_root_replaces_whole_document():
    assert apply_patch({"a": 1}, [_op("add", "", [1, 2])]) == [1, 2]


def test_add_array_index_past_end_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("add", "/3", 2)])


def test_add_array_index_with_leading_zero_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1, 2], [_op("add", "/01", 2)])


def test_add_array_non_numeric_index_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("add", "/x", 2)])


def test_add_array_huge_index_rejected_without_overflow():
    huge = "9" * 5000
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("add", "/" + huge, 2)])


def test_add_missing_parent_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({}, [_op("add", "/a/b", 1)])


def test_add_into_scalar_parent_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [_op("add", "/a/b", 1)])


def test_add_copies_value_so_later_mutation_does_not_alias():
    value = {"k": [1]}
    result = apply_patch({}, [_op("add", "/x", value)])
    value["k"].append(2)
    assert result == {"x": {"k": [1]}}


# ---------------------------------------------------------------- remove


def test_remove_object_member():
    assert apply_patch({"a": 1, "b": 2}, [_op("remove", "/a")]) == {"b": 2}


def test_remove_array_element_shifts_following():
    assert apply_patch([1, 2, 3], [_op("remove", "/1")]) == [1, 3]


def test_remove_missing_member_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [_op("remove", "/b")])


def test_remove_array_index_out_of_range_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("remove", "/1")])


def test_remove_dash_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("remove", "/-")])


def test_remove_root_rejected_at_parse_time():
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": "remove", "path": ""}])


def test_remove_with_value_rejected():
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": "remove", "path": "/a", "value": 1}])


# ---------------------------------------------------------------- replace


def test_replace_object_member():
    assert apply_patch({"a": 1}, [_op("replace", "/a", 5)]) == {"a": 5}


def test_replace_array_element():
    assert apply_patch([1, 2], [_op("replace", "/0", "x")]) == ["x", 2]


def test_replace_root():
    assert apply_patch({"a": 1}, [_op("replace", "", None)]) is None


def test_replace_missing_member_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [_op("replace", "/b", 1)])


def test_replace_array_dash_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("replace", "/-", 1)])


def test_replace_array_out_of_range_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch([1], [_op("replace", "/1", 1)])


# ---------------------------------------------------------------- test


def test_test_passes_and_leaves_document_unchanged():
    doc = {"a": [1, {"b": "x"}]}
    assert apply_patch(doc, [_op("test", "/a", [1, {"b": "x"}])]) == doc


def test_test_failure_raises_test_failed():
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": 1}, [_op("test", "/a", 2)])


def test_test_missing_path_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [_op("test", "/b", 1)])


def test_test_root():
    assert apply_patch([1], [_op("test", "", [1])]) == [1]


def test_test_bool_is_not_equal_to_int():
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": 1}, [_op("test", "/a", True)])
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": False}, [_op("test", "/a", 0)])


def test_test_int_equals_float_numerically():
    assert apply_patch({"a": 1}, [_op("test", "/a", 1.0)]) == {"a": 1}


def test_test_null_only_equals_null():
    with pytest.raises(PatchTestFailed):
        apply_patch({"a": None}, [_op("test", "/a", 0)])
    assert apply_patch({"a": None}, [_op("test", "/a", None)]) == {"a": None}


def test_test_object_key_order_irrelevant():
    assert apply_patch({"a": 1, "b": 2}, [_op("test", "", {"b": 2, "a": 1})]) == {"a": 1, "b": 2}


def test_test_through_array_index_into_scalar_rejected():
    with pytest.raises(PatchApplyError):
        apply_patch({"a": 1}, [_op("test", "/a/0", 1)])


# ---------------------------------------------------------------- atomicity


def test_failure_mid_patch_leaves_input_untouched():
    doc = {"a": [1, 2], "b": {"c": 1}}
    snapshot = copy.deepcopy(doc)
    patch = [_op("add", "/a/-", 3), _op("replace", "/b/c", 2), _op("remove", "/missing")]
    with pytest.raises(PatchApplyError):
        apply_patch(doc, patch)
    assert doc == snapshot


def test_failed_test_op_rolls_back_earlier_ops():
    doc = {"x": 1}
    with pytest.raises(PatchTestFailed):
        apply_patch(doc, [_op("add", "/y", 2), _op("test", "/x", 99)])
    assert doc == {"x": 1}


def test_success_returns_new_object_not_same_identity():
    doc = {"x": 1}
    result = apply_patch(doc, [_op("replace", "/x", 2)])
    assert result == {"x": 2}
    assert doc == {"x": 1}
    assert result is not doc


def test_operations_apply_in_order():
    result = apply_patch([], [_op("add", "/-", 1), _op("add", "/-", 2), _op("remove", "/0")])
    assert result == [2]


def test_error_message_names_operation_index():
    with pytest.raises(PatchApplyError, match="operation 1"):
        apply_patch({"a": 1}, [_op("replace", "/a", 2), _op("remove", "/zz")])


def test_empty_patch_returns_equal_copy():
    doc = {"a": [1]}
    result = apply_patch(doc, [])
    assert result == doc
    assert result is not doc
    assert result["a"] is not doc["a"]


def test_accepts_prebuilt_operations():
    op = PatchOperation(op="replace", path="/a", tokens=("a",), value=3, has_value=True)
    assert apply_patch({"a": 1}, [op]) == {"a": 3}


def test_accepts_tuple_of_operations_from_parse():
    ops = parse_patch([_op("add", "/b", 2)])
    assert apply_patch({"a": 1}, ops) == {"a": 1, "b": 2}


# ---------------------------------------------------------------- parse_patch


def test_parse_returns_frozen_records_in_order():
    ops = parse_patch([_op("add", "/a", 1), _op("remove", "/a")])
    assert [o.op for o in ops] == ["add", "remove"]
    assert ops[0].tokens == ("a",)
    assert ops[0].has_value is True
    assert ops[1].has_value is False
    with pytest.raises(Exception):
        ops[0].op = "remove"  # frozen dataclass


def test_parse_empty_patch():
    assert parse_patch([]) == ()


@pytest.mark.parametrize("bad", [None, {}, "x", ({"op": "add"},), 3])
def test_parse_non_list_rejected(bad):
    with pytest.raises(InvalidPatchError):
        parse_patch(bad)


@pytest.mark.parametrize("bad", ["add", None, 1, ["add"], {"op": "add"}])
def test_parse_operation_must_be_object(bad):
    with pytest.raises(InvalidPatchError):
        parse_patch([bad])


def test_parse_missing_op_rejected():
    with pytest.raises(InvalidPatchError, match="'op'"):
        parse_patch([{"path": "/a", "value": 1}])


def test_parse_missing_path_rejected():
    with pytest.raises(InvalidPatchError, match="'path'"):
        parse_patch([{"op": "add", "value": 1}])


def test_parse_missing_value_rejected_for_value_ops():
    for op in ("add", "replace", "test"):
        with pytest.raises(InvalidPatchError, match="value"):
            parse_patch([{"op": op, "path": "/a"}])


@pytest.mark.parametrize("bad", [None, 1, ["move"], {"x": 1}, True])
def test_parse_op_wrong_type_rejected(bad):
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": bad, "path": "/a", "value": 1}])


@pytest.mark.parametrize("op", ["move", "copy", "ADD", "", "Add"])
def test_parse_unsupported_op_rejected(op):
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": op, "path": "/a", "value": 1}])


def test_parse_unknown_member_rejected():
    with pytest.raises(InvalidPatchError, match="unknown"):
        parse_patch([{"op": "add", "path": "/a", "value": 1, "from": "/b"}])


def test_parse_unknown_member_with_non_string_key_rejected_cleanly():
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": "add", "path": "/a", "value": 1, 5: "x"}])


def test_parse_path_wrong_type_rejected():
    with pytest.raises(InvalidPatchError):
        parse_patch([{"op": "add", "path": 3, "value": 1}])


def test_parse_path_bad_pointer_rejected_with_index():
    with pytest.raises(InvalidPatchError, match="operation 0"):
        parse_patch([{"op": "add", "path": "a", "value": 1}])


def test_parse_rejects_non_finite_float_value():
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(InvalidDocumentError):
            parse_patch([_op("add", "/a", bad)])


def test_parse_rejects_non_json_value_type():
    with pytest.raises(InvalidDocumentError):
        parse_patch([_op("add", "/a", (1, 2))])
    with pytest.raises(InvalidDocumentError):
        parse_patch([_op("add", "/a", {1, 2})])
    with pytest.raises(InvalidDocumentError):
        parse_patch([_op("add", "/a", object())])


def test_parse_rejects_non_string_object_key_in_value():
    with pytest.raises(InvalidDocumentError):
        parse_patch([_op("add", "/a", {1: "x"})])


def test_parse_accepts_huge_int_value_without_conversion():
    big = 10 ** 400
    ops = parse_patch([_op("add", "/a", big)])
    assert ops[0].value == big


def test_parse_accepts_none_as_explicit_value():
    ops = parse_patch([_op("add", "/a", None)])
    assert ops[0].has_value is True and ops[0].value is None


def test_parse_value_list_containing_list_does_not_hash():
    ops = parse_patch([_op("test", "/a", [[1], [2]])])
    assert ops[0].value == [[1], [2]]


def test_parse_copies_value():
    value = {"k": 1}
    ops = parse_patch([_op("add", "/a", value)])
    value["k"] = 2
    assert ops[0].value == {"k": 1}


# ---------------------------------------------------------------- document validation


def test_document_with_non_finite_float_rejected():
    with pytest.raises(InvalidDocumentError):
        apply_patch({"a": math.nan}, [])


def test_document_with_tuple_rejected():
    with pytest.raises(InvalidDocumentError):
        apply_patch({"a": (1,)}, [])


def test_document_with_non_string_key_rejected():
    with pytest.raises(InvalidDocumentError):
        apply_patch({1: "a"}, [])


def test_document_with_set_rejected_without_hash_error():
    with pytest.raises(InvalidDocumentError):
        apply_patch([{1}], [])


def test_document_cycle_rejected():
    doc = {}
    doc["self"] = doc
    with pytest.raises(InvalidDocumentError, match="cycle"):
        apply_patch(doc, [])


def test_shared_but_acyclic_references_allowed():
    shared = [1]
    assert apply_patch({"a": shared, "b": shared}, []) == {"a": [1], "b": [1]}


def test_deep_nesting_rejected_not_recursion_error():
    doc = None
    for _ in range(MAX_DEPTH + 5):
        doc = [doc]
    with pytest.raises(InvalidDocumentError, match="deeper"):
        apply_patch(doc, [])


def test_nesting_at_limit_accepted_boundary():
    doc = None
    for _ in range(MAX_DEPTH - 1):
        doc = [doc]
    validate_json_value(doc)


def test_validate_json_value_accepts_scalars_and_empties():
    for v in (None, True, False, 0, -1, 1.5, "", "x", [], {}):
        validate_json_value(v)


def test_validate_json_value_rejects_bytes():
    with pytest.raises(InvalidDocumentError):
        validate_json_value(b"x")


def test_bad_patch_argument_type_rejected():
    with pytest.raises(InvalidPatchError):
        apply_patch({}, 5)
    with pytest.raises(InvalidPatchError):
        apply_patch({}, [object()])
    with pytest.raises(InvalidPatchError):
        apply_patch({}, [PatchOperation(op="move", path="", tokens=())])


def test_prebuilt_operation_missing_value_rejected():
    op = PatchOperation(op="add", path="/a", tokens=("a",))
    with pytest.raises(InvalidPatchError):
        apply_patch({}, [op])


def test_prebuilt_remove_root_rejected():
    op = PatchOperation(op="remove", path="", tokens=())
    with pytest.raises(InvalidPatchError):
        apply_patch({"a": 1}, [op])


def test_single_operation_not_list_rejected():
    op = PatchOperation(op="remove", path="/a", tokens=("a",))
    with pytest.raises(InvalidPatchError):
        apply_patch({"a": 1}, op)


# ---------------------------------------------------------------- json_equal


def test_json_equal_basic():
    assert json_equal([1, {"a": None}], [1.0, {"a": None}])
    assert not json_equal([1], [1, 2])
    assert not json_equal({"a": 1}, {"b": 1})
    assert not json_equal("1", 1)
    assert not json_equal(None, False)
    assert not json_equal([], {})


def test_json_equal_bool_distinct_from_int_nested():
    assert not json_equal({"a": [True]}, {"a": [1]})


def test_error_hierarchy():
    assert issubclass(InvalidPatchError, JSONPatchError)
    assert issubclass(InvalidDocumentError, JSONPatchError)
    assert issubclass(PatchApplyError, JSONPatchError)
    assert issubclass(PatchTestFailed, PatchApplyError)
    assert issubclass(JSONPatchError, ValueError)


def test_multiple_ops_deterministic_result():
    patch = [_op("add", "/list/-", 3), _op("replace", "/name", "b"), _op("remove", "/list/0")]
    doc = {"list": [1, 2], "name": "a"}
    first = apply_patch(doc, patch)
    second = apply_patch(doc, patch)
    assert first == second == {"list": [2, 3], "name": "b"}
    assert list(first) == ["list", "name"]
