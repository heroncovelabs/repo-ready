import hashlib
import json
from collections import OrderedDict
from enum import IntEnum

import pytest

from repo_ready.d28c_json_canonical_229 import (
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonicalize,
    encode,
)


class Level(IntEnum):
    LOW = 1


def test_nested_structure_is_sorted_and_compact():
    value = {"b": [3, {"z": None, "a": True}], "a": {"y": 1.5, "x": "s"}}
    assert canonicalize(value) == b'{"a":{"x":"s","y":1.5},"b":[3,{"a":true,"z":null}]}'


def test_key_insertion_order_does_not_change_output():
    first = {"one": 1, "two": 2, "three": {"c": 3, "a": 1}}
    second = {"three": {"a": 1, "c": 3}, "two": 2, "one": 1}
    assert canonicalize(first) == canonicalize(second)
    assert canonical_digest(first) == canonical_digest(second)


def test_list_order_is_preserved():
    assert canonicalize([3, 1, 2]) == b"[3,1,2]"


def test_tuple_encodes_like_list():
    assert canonicalize((1, (2, 3))) == canonicalize([1, [2, 3]]) == b"[1,[2,3]]"


def test_keys_sorted_by_code_point():
    value = {"b": 0, "B": 0, "a": 0, "é": 0, "": 0}
    assert canonicalize(value) == '{"":0,"B":0,"a":0,"b":0,"é":0}'.encode("utf-8")


def test_non_ascii_emitted_as_utf8():
    assert canonicalize({"k": "café ☃"}) == '{"k":"café ☃"}'.encode("utf-8")


def test_control_characters_escaped():
    assert canonicalize('a"b\\c\n\t\x00') == b'"a\\"b\\\\c\\n\\t\\u0000"'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, b"{}"),
        ([], b"[]"),
        ((), b"[]"),
        ("", b'""'),
        (None, b"null"),
        (True, b"true"),
        (False, b"false"),
        (0, b"0"),
        (-0.0, b"-0.0"),
        ({"": []}, b'{"":[]}'),
    ],
)
def test_empty_and_scalar_values(value, expected):
    assert canonicalize(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2**63, b"9223372036854775808"),
        (-(2**63) - 1, b"-9223372036854775809"),
        (1.7976931348623157e308, b"1.7976931348623157e+308"),
        (5e-324, b"5e-324"),
        (0.1, b"0.1"),
    ],
)
def test_numeric_boundaries(value, expected):
    assert canonicalize(value) == expected


def test_output_round_trips_through_json():
    value = {"list": [1, 2.5, "x", None, False], "nested": {"deep": {"deeper": []}}}
    assert json.loads(canonicalize(value)) == value


def test_shared_non_cyclic_reference_allowed():
    shared = [1]
    assert canonicalize({"a": shared, "b": shared}) == b'{"a":[1],"b":[1]}'


def test_digest_is_sha256_of_bytes():
    value = {"a": 1}
    assert canonical_digest(value) == hashlib.sha256(b'{"a":1}').hexdigest()


def test_known_digest_is_stable():
    assert canonical_digest({}) == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


def test_encode_returns_document():
    doc = encode({"b": 2, "a": [1]})
    assert doc == CanonicalDocument(
        data=b'{"a":[1],"b":2}', sha256=hashlib.sha256(b'{"a":[1],"b":2}').hexdigest()
    )
    assert doc.text == '{"a":[1],"b":2}'


def test_document_is_frozen():
    doc = encode([])
    with pytest.raises(AttributeError):
        doc.data = b"{}"  # type: ignore[misc]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(bad):
    with pytest.raises(CanonicalJSONError) as info:
        canonicalize({"a": [0, bad]})
    assert info.value.path == "$.a[1]"
    assert "non-finite" in str(info.value)


@pytest.mark.parametrize("key", [1, 1.0, None, True, ("t",)])
def test_non_string_keys_rejected(key):
    with pytest.raises(CanonicalJSONError, match="object key must be str") as info:
        canonicalize({"outer": {key: 1}})
    assert info.value.path == "$.outer"


@pytest.mark.parametrize(
    "bad",
    [b"bytes", {1, 2}, frozenset(), object(), Level.LOW, OrderedDict(a=1), 1 + 2j],
)
def test_unsupported_types_rejected(bad):
    with pytest.raises(CanonicalJSONError, match="unsupported type") as info:
        canonicalize([bad])
    assert info.value.path == "$[0]"


def test_lone_surrogate_value_rejected():
    with pytest.raises(CanonicalJSONError, match="lone surrogate") as info:
        canonicalize({"k": "\ud800"})
    assert info.value.path == "$.k"


def test_lone_surrogate_key_rejected():
    with pytest.raises(CanonicalJSONError, match="lone surrogate") as info:
        canonicalize({"\udfff": 1})
    assert info.value.path == "$"


def test_self_referencing_list_rejected():
    value: list = [1]
    value.append(value)
    with pytest.raises(CanonicalJSONError, match="reference cycle") as info:
        canonicalize(value)
    assert info.value.path == "$[1]"


def test_self_referencing_dict_rejected():
    value: dict = {}
    value["self"] = {"again": value}
    with pytest.raises(CanonicalJSONError, match="reference cycle") as info:
        canonical_digest(value)
    assert info.value.path == "$.self.again"


def test_oversized_integer_rejected():
    with pytest.raises(CanonicalJSONError, match="too many digits"):
        encode(10**5000)


def test_error_is_value_error():
    with pytest.raises(ValueError):
        canonicalize(float("nan"))
