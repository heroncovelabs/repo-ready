import hashlib

import pytest

from repo_ready.d28c_json_canonical_129 import (
    MAX_DEPTH,
    CanonicalDocument,
    CanonicalJSONError,
    canonical_digest,
    canonical_json_bytes,
    canonicalize,
)


def _nested_lists(levels: int) -> list:
    value: list = []
    for _ in range(levels - 1):
        value = [value]
    return value


def test_sorts_keys_and_strips_whitespace():
    assert canonical_json_bytes({"b": 1, "a": [1, 2, {"d": None, "c": True}]}) == (
        b'{"a":[1,2,{"c":true,"d":null}],"b":1}'
    )


def test_output_is_independent_of_insertion_order():
    first = {"x": 1, "y": {"p": 2, "q": 3}}
    second = {"y": {"q": 3, "p": 2}, "x": 1}
    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert canonical_digest(first) == canonical_digest(second)


def test_keys_sort_by_code_point():
    assert canonical_json_bytes({"b": 0, "B": 0, "a": 0, "é": 0, "10": 0, "9": 0}) == (
        '{"10":0,"9":0,"B":0,"a":0,"b":0,"é":0}'.encode("utf-8")
    )


def test_list_order_is_preserved_and_tuples_are_arrays():
    assert canonical_json_bytes([3, 1, 2]) == b"[3,1,2]"
    assert canonical_json_bytes((3, "a")) == b'[3,"a"]'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, b"{}"),
        ([], b"[]"),
        ("", b'""'),
        (None, b"null"),
        (True, b"true"),
        (False, b"false"),
        (0, b"0"),
        (-1, b"-1"),
        (2**64, b"18446744073709551616"),
        (1.5, b"1.5"),
        (-0.0, b"-0.0"),
        (1e300, b"1e+300"),
        ({"": ""}, b'{"":""}'),
    ],
)
def test_scalars_and_empty_values(value, expected):
    assert canonical_json_bytes(value) == expected


def test_non_ascii_text_is_emitted_as_utf8():
    assert canonical_json_bytes({"name": "café ☃"}) == '{"name":"café ☃"}'.encode("utf-8")


def test_control_characters_and_quotes_are_escaped():
    assert canonical_json_bytes('a"b\\c\n\x01') == b'"a\\"b\\\\c\\n\\u0001"'


def test_shared_non_circular_references_are_allowed():
    shared = [1]
    assert canonical_json_bytes({"a": shared, "b": shared}) == b'{"a":[1],"b":[1]}'


def test_canonicalize_returns_bytes_and_digest():
    document = canonicalize({"k": "v"})
    assert isinstance(document, CanonicalDocument)
    assert document.data == b'{"k":"v"}'
    assert document.text == '{"k":"v"}'
    assert document.sha256 == hashlib.sha256(b'{"k":"v"}').hexdigest()
    assert canonical_digest({"k": "v"}) == document.sha256


def test_known_digest_of_empty_object():
    assert canonical_digest({}) == (
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    )


def test_maximum_depth_is_accepted():
    assert canonical_json_bytes(_nested_lists(MAX_DEPTH)) == (
        b"[" * MAX_DEPTH + b"]" * MAX_DEPTH
    )


def test_depth_beyond_maximum_is_rejected():
    with pytest.raises(CanonicalJSONError, match="maximum depth"):
        canonical_json_bytes(_nested_lists(MAX_DEPTH + 1))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_are_rejected(value):
    with pytest.raises(CanonicalJSONError, match="non-finite") as excinfo:
        canonical_json_bytes({"outer": [0, value]})
    assert excinfo.value.path == "/outer/1"


@pytest.mark.parametrize("key", [1, None, 1.5, ("a",), True])
def test_non_string_keys_are_rejected(key):
    with pytest.raises(CanonicalJSONError, match="must be str") as excinfo:
        canonical_json_bytes({"outer": {key: 1}})
    assert excinfo.value.path == "/outer"


@pytest.mark.parametrize("value", [b"bytes", {1, 2}, object(), 1 + 2j])
def test_unsupported_types_are_rejected(value):
    with pytest.raises(CanonicalJSONError, match="unsupported type"):
        canonical_json_bytes([value])


def test_lone_surrogate_in_string_is_rejected():
    with pytest.raises(CanonicalJSONError, match="string is not valid UTF-8"):
        canonical_json_bytes(["\ud800"])


def test_lone_surrogate_in_key_is_rejected():
    with pytest.raises(CanonicalJSONError, match="object key is not valid UTF-8"):
        canonical_json_bytes({"\udfff": 1})


def test_circular_reference_is_rejected():
    loop: dict = {}
    loop["self"] = loop
    with pytest.raises(CanonicalJSONError, match="circular reference") as excinfo:
        canonical_json_bytes(loop)
    assert excinfo.value.path == "/self"


def test_error_path_escapes_pointer_characters():
    with pytest.raises(CanonicalJSONError) as excinfo:
        canonical_json_bytes({"a/b": {"c~d": float("nan")}})
    assert excinfo.value.path == "/a~1b/c~0d"
    assert isinstance(excinfo.value, ValueError)


def test_canonical_document_is_immutable():
    document = canonicalize([])
    with pytest.raises(AttributeError):
        document.data = b"{}"  # type: ignore[misc]
