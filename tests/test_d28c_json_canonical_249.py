import dataclasses
import hashlib

import pytest

from repo_ready.d28c_json_canonical_249 import (
    MAX_DEPTH,
    CanonicalDigest,
    CanonicalJSONError,
    canonical_digest,
    canonicalize,
)


def _nested_lists(depth: int) -> list:
    value: list = []
    for _ in range(depth - 1):
        value = [value]
    return value


def test_sorts_keys_and_drops_whitespace():
    assert canonicalize({"b": 1, "a": [True, None, "x"]}) == b'{"a":[true,null,"x"],"b":1}'


def test_nested_dicts_are_sorted_at_every_level():
    value = {"z": {"y": 1, "x": {"d": 2, "c": 3}}, "a": 0}
    assert canonicalize(value) == b'{"a":0,"z":{"x":{"c":3,"d":2},"y":1}}'


def test_output_is_independent_of_insertion_order():
    first = {"one": 1, "two": 2, "three": {"b": 2, "a": 1}}
    second = {"three": {"a": 1, "b": 2}, "two": 2, "one": 1}
    assert canonicalize(first) == canonicalize(second)
    assert canonical_digest(first) == canonical_digest(second)


def test_list_order_is_preserved():
    assert canonicalize([3, 1, 2]) == b"[3,1,2]"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, b"{}"),
        ([], b"[]"),
        ("", b'""'),
        ({"": ""}, b'{"":""}'),
        (None, b"null"),
        (True, b"true"),
        (False, b"false"),
        (0, b"0"),
    ],
)
def test_empty_and_scalar_values(value, expected):
    assert canonicalize(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2**64, b"18446744073709551616"),
        (-(2**63), b"-9223372036854775808"),
        (1.5, b"1.5"),
        (-0.0, b"-0.0"),
        (1e308, b"1e+308"),
        (5e-324, b"5e-324"),
    ],
)
def test_numeric_boundaries(value, expected):
    assert canonicalize(value) == expected


def test_non_ascii_is_emitted_as_utf8():
    assert canonicalize({"k": "café ☃"}) == '{"k":"café ☃"}'.encode()


def test_control_characters_and_quotes_are_escaped():
    assert canonicalize('a"b\\c\n\x01') == b'"a\\"b\\\\c\\n\\u0001"'


def test_keys_sort_by_code_point():
    assert canonicalize({"b": 1, "B": 2, "é": 3, "a": 4}) == '{"B":2,"a":4,"b":1,"é":3}'.encode()


def test_shared_non_cyclic_references_are_allowed():
    shared = [1, 2]
    assert canonicalize({"a": shared, "b": shared}) == b'{"a":[1,2],"b":[1,2]}'


def test_max_depth_is_accepted():
    assert canonicalize(_nested_lists(MAX_DEPTH)) == b"[" * MAX_DEPTH + b"]" * MAX_DEPTH


def test_depth_beyond_max_is_rejected():
    with pytest.raises(CanonicalJSONError, match="MAX_DEPTH"):
        canonicalize(_nested_lists(MAX_DEPTH + 1))


def test_digest_matches_sha256_of_canonical_bytes():
    result = canonical_digest({"b": [1, 2], "a": "x"})
    assert result.canonical == b'{"a":"x","b":[1,2]}'
    assert result.sha256 == hashlib.sha256(result.canonical).hexdigest()


def test_digest_of_empty_object_is_stable():
    assert canonical_digest({}).sha256 == (
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    )


def test_digest_is_frozen():
    result = canonical_digest([])
    assert isinstance(result, CanonicalDigest)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.sha256 = "0"  # type: ignore[misc]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected(bad):
    with pytest.raises(CanonicalJSONError, match="non-finite"):
        canonicalize({"outer": [1, {"x": bad}]})


def test_error_reports_path_of_offending_value():
    with pytest.raises(CanonicalJSONError, match=r"^\$\['outer'\]\[1\]\['x'\]: "):
        canonicalize({"outer": [1, {"x": float("nan")}]})


@pytest.mark.parametrize(
    "bad",
    [(1, 2), {1, 2}, b"bytes", object(), {"k": (1,)}, [frozenset()]],
)
def test_unsupported_types_are_rejected(bad):
    with pytest.raises(CanonicalJSONError, match="unsupported type"):
        canonicalize(bad)


@pytest.mark.parametrize("key", [1, None, True, 1.5, ("t",)])
def test_non_string_keys_are_rejected(key):
    with pytest.raises(CanonicalJSONError, match="must be str"):
        canonicalize({key: "v"})


def test_lone_surrogates_are_rejected():
    with pytest.raises(CanonicalJSONError, match="not valid Unicode"):
        canonicalize(["\ud800"])
    with pytest.raises(CanonicalJSONError, match="not valid Unicode"):
        canonicalize({"\udfff": 1})


def test_reference_cycles_are_rejected():
    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises(CanonicalJSONError, match="cycle"):
        canonicalize(cyclic)

    looped: dict = {}
    looped["self"] = {"back": looped}
    with pytest.raises(CanonicalJSONError, match="cycle"):
        canonical_digest(looped)


def test_error_is_a_value_error():
    assert issubclass(CanonicalJSONError, ValueError)
