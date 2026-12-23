"""Tests for the canonical JSON writer."""

from __future__ import annotations

import enum
import json

import pytest

from repo_ready.json_canonical_jcs_writer_c23p1 import (
    CanonicalJSONError,
    canonical_dumps,
    canonical_dumps_bytes,
)


class _Color(enum.IntEnum):
    RED = 3


class _Label(str):
    pass


def test_sorts_object_keys_and_drops_whitespace() -> None:
    assert canonical_dumps({"b": 1, "a": [1, 2], "c": {"z": 0, "y": None}}) == (
        '{"a":[1,2],"b":1,"c":{"y":null,"z":0}}'
    )


def test_insertion_order_does_not_change_output() -> None:
    first = canonical_dumps({"x": 1, "y": 2, "z": 3})
    second = canonical_dumps({"z": 3, "y": 2, "x": 1})
    assert first == second == '{"x":1,"y":2,"z":3}'


def test_keys_sort_by_utf16_code_units() -> None:
    # U+FFFD (BMP, unit 0xFFFD) sorts after U+1F600 (surrogates 0xD83D...).
    value = {"\uffff": 1, "\U0001f600": 2, "a": 3}
    assert canonical_dumps(value) == '{"a":3,"\U0001f600":2,"\uffff":1}'


def test_scalars() -> None:
    assert canonical_dumps(None) == "null"
    assert canonical_dumps(True) == "true"
    assert canonical_dumps(False) == "false"
    assert canonical_dumps("hi") == '"hi"'
    assert canonical_dumps(0) == "0"
    assert canonical_dumps(-42) == "-42"
    assert canonical_dumps(10**30) == "1" + "0" * 30


def test_bool_is_not_treated_as_int() -> None:
    assert canonical_dumps([True, 1, False, 0]) == "[true,1,false,0]"


def test_empty_containers() -> None:
    assert canonical_dumps({}) == "{}"
    assert canonical_dumps([]) == "[]"
    assert canonical_dumps(()) == "[]"
    assert canonical_dumps({"a": {}, "b": []}) == '{"a":{},"b":[]}'


def test_tuple_is_written_as_array() -> None:
    assert canonical_dumps((1, "a", (2,))) == '[1,"a",[2]]'


def test_string_escapes() -> None:
    assert canonical_dumps('say "hi"\\') == '"say \\"hi\\"\\\\"'
    assert canonical_dumps("\b\f\n\r\t") == '"\\b\\f\\n\\r\\t"'
    assert canonical_dumps("\x00\x01\x1f\x7f") == '"\\u0000\\u0001\\u001f\x7f"'


def test_non_ascii_is_written_literally() -> None:
    text = "caf\u00e9 \u4e2d \U0001f600"
    assert canonical_dumps(text) == '"' + text + '"'
    assert canonical_dumps_bytes(text) == ('"' + text + '"').encode("utf-8")


def test_str_subclass_and_int_subclass_are_accepted() -> None:
    assert canonical_dumps({_Label("k"): _Color.RED}) == '{"k":3}'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (-0.0, "0"),
        (1.0, "1"),
        (1.5, "1.5"),
        (-2.25, "-2.25"),
        (0.1, "0.1"),
        (100.0, "100"),
        (1e20, "100000000000000000000"),
        (1e21, "1e+21"),
        (1e16, "10000000000000000"),
        (0.001, "0.001"),
        (1e-6, "0.000001"),
        (1.5e-7, "1.5e-7"),
        (1.5e300, "1.5e+300"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (123456.789, "123456.789"),
    ],
)
def test_float_formatting_matches_ecmascript(value: float, expected: str) -> None:
    assert canonical_dumps(value) == expected


def test_float_output_round_trips_through_json() -> None:
    for value in (0.3, 2.5e-5, 6.02214076e23, -1.25e-12):
        assert json.loads(canonical_dumps(value)) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected(value: float) -> None:
    with pytest.raises(CanonicalJSONError, match="non-finite"):
        canonical_dumps(value)


def test_non_finite_floats_are_rejected_when_nested() -> None:
    with pytest.raises(CanonicalJSONError):
        canonical_dumps({"a": [1, {"b": float("nan")}]})
    with pytest.raises(CanonicalJSONError):
        canonical_dumps([float("inf")])


def test_lone_surrogate_string_is_rejected() -> None:
    with pytest.raises(CanonicalJSONError, match="lone surrogate"):
        canonical_dumps("\ud800")
    with pytest.raises(CanonicalJSONError, match="lone surrogate"):
        canonical_dumps({"\udfff": 1})


def test_non_string_key_is_rejected() -> None:
    with pytest.raises(TypeError, match="object keys must be str"):
        canonical_dumps({1: "a"})
    with pytest.raises(TypeError):
        canonical_dumps({None: 1})


@pytest.mark.parametrize("value", [{1, 2}, b"bytes", object(), 1 + 2j])
def test_unsupported_types_raise_type_error(value: object) -> None:
    with pytest.raises(TypeError, match="unsupported type"):
        canonical_dumps(value)


def test_unsupported_value_nested_inside_container() -> None:
    with pytest.raises(TypeError):
        canonical_dumps({"a": [set()]})


def test_circular_list_is_rejected() -> None:
    value: list[object] = []
    value.append(value)
    with pytest.raises(CanonicalJSONError, match="circular"):
        canonical_dumps(value)


def test_circular_dict_is_rejected() -> None:
    value: dict[str, object] = {}
    value["self"] = value
    with pytest.raises(CanonicalJSONError, match="circular"):
        canonical_dumps(value)


def test_shared_but_acyclic_reference_is_allowed() -> None:
    shared = [1]
    assert canonical_dumps({"a": shared, "b": shared}) == '{"a":[1],"b":[1]}'


def test_depth_limit_allows_exact_maximum() -> None:
    nested: object = 1
    for _ in range(3):
        nested = [nested]
    assert canonical_dumps(nested, max_depth=3) == "[[[1]]]"


def test_depth_limit_rejects_one_more_level() -> None:
    nested: object = 1
    for _ in range(4):
        nested = [nested]
    with pytest.raises(CanonicalJSONError, match="max_depth=3"):
        canonical_dumps(nested, max_depth=3)


def test_zero_depth_allows_only_scalars() -> None:
    assert canonical_dumps(5, max_depth=0) == "5"
    with pytest.raises(CanonicalJSONError):
        canonical_dumps([], max_depth=0)


@pytest.mark.parametrize("bad", [-1, 1.0, "3", None])
def test_invalid_max_depth_is_rejected(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        canonical_dumps(1, max_depth=bad)  # type: ignore[arg-type]


def test_bool_max_depth_is_rejected() -> None:
    with pytest.raises(TypeError):
        canonical_dumps(1, max_depth=True)


def test_dumps_bytes_is_utf8_encoding_of_text() -> None:
    value = {"k": ["\u00e9", 1.5, None]}
    assert canonical_dumps_bytes(value) == canonical_dumps(value).encode("utf-8")
    assert canonical_dumps_bytes(value) == '{"k":["é",1.5,null]}'.encode("utf-8")


def test_output_is_valid_json_for_standard_loader() -> None:
    value = {"z": [1, 2.5, "x\ny"], "a": {"nested": True, "n": None}}
    assert json.loads(canonical_dumps(value)) == value


def test_repeated_calls_are_identical() -> None:
    value = {"b": [3.25, 1e-9], "a": "text"}
    assert canonical_dumps(value) == canonical_dumps(value)
