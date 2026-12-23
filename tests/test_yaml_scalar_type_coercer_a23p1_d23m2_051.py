from decimal import Decimal

import pytest

from repo_ready.yaml_scalar_type_coercer_a23p1_d23m2_051 import (
    CoercedScalar,
    ScalarKind,
    classify_scalar,
    coerce_scalar,
)


@pytest.mark.parametrize("token", ["", "~", "null", "Null", "NULL"])
def test_null_tokens(token: str) -> None:
    result = coerce_scalar(token)
    assert result == CoercedScalar(ScalarKind.NULL, None, token)


@pytest.mark.parametrize("token", ["true", "True", "TRUE"])
def test_true_tokens(token: str) -> None:
    assert coerce_scalar(token) == CoercedScalar(ScalarKind.BOOL, True, token)


@pytest.mark.parametrize("token", ["false", "False", "FALSE"])
def test_false_tokens(token: str) -> None:
    assert coerce_scalar(token) == CoercedScalar(ScalarKind.BOOL, False, token)


@pytest.mark.parametrize(
    "token, expected",
    [
        ("0", 0),
        ("+12", 12),
        ("-7", -7),
        ("0012", 12),
        ("0o17", 15),
        ("0x1F", 31),
        ("0xff", 255),
    ],
)
def test_int_tokens(token: str, expected: int) -> None:
    result = coerce_scalar(token)
    assert result.kind is ScalarKind.INT
    assert result.value == expected
    assert type(result.value) is int


@pytest.mark.parametrize(
    "token, expected",
    [
        ("1.5", Decimal("1.5")),
        (".5", Decimal("0.5")),
        ("-.5", Decimal("-0.5")),
        ("+1e3", Decimal("1E+3")),
        ("6.02e-23", Decimal("6.02E-23")),
        ("1.", Decimal("1")),
        ("0.1", Decimal("0.1")),
    ],
)
def test_decimal_tokens(token: str, expected: Decimal) -> None:
    result = coerce_scalar(token)
    assert result.kind is ScalarKind.DECIMAL
    assert result.value == expected
    assert isinstance(result.value, Decimal)


@pytest.mark.parametrize(
    "token, expected",
    [
        (".inf", Decimal("Infinity")),
        (".Inf", Decimal("Infinity")),
        (".INF", Decimal("Infinity")),
        ("+.inf", Decimal("Infinity")),
        ("-.inf", Decimal("-Infinity")),
    ],
)
def test_infinity_tokens(token: str, expected: Decimal) -> None:
    result = coerce_scalar(token)
    assert result.kind is ScalarKind.DECIMAL
    assert result.value == expected


@pytest.mark.parametrize("token", [".nan", ".NaN", ".NAN"])
def test_nan_tokens(token: str) -> None:
    result = coerce_scalar(token)
    assert result.kind is ScalarKind.DECIMAL
    assert result.value.is_nan()


@pytest.mark.parametrize(
    "token",
    [
        "yes",
        "no",
        "on",
        "off",
        "y",
        "nULL",
        "tRue",
        "1_000",
        "0b101",
        "0X1F",
        "0O17",
        "-0x1F",
        "+0x1F",
        "0o8",
        "0xG",
        "1e",
        "e5",
        ".",
        "-",
        "+",
        ".inf.",
        "inf",
        "nan",
        "1.2.3",
        " 1",
        "1 ",
        " null",
        "~a",
        "hello",
    ],
)
def test_string_tokens(token: str) -> None:
    result = coerce_scalar(token)
    assert result == CoercedScalar(ScalarKind.STRING, token, token)
    assert classify_scalar(token) is ScalarKind.STRING


def test_classify_matches_coerce_kind() -> None:
    for token in ["", "true", "42", "1.0", ".nan", "word"]:
        assert classify_scalar(token) is coerce_scalar(token).kind


def test_raw_is_preserved() -> None:
    assert coerce_scalar("0x10").raw == "0x10"
    assert coerce_scalar("0x10").value == 16


def test_coerced_scalar_is_frozen() -> None:
    result = coerce_scalar("1")
    with pytest.raises(AttributeError):
        result.value = 2  # type: ignore[misc]


@pytest.mark.parametrize("bad", [None, 1, 1.5, True, b"true", ["x"]])
def test_non_string_tokens_raise_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="scalar token must be str"):
        coerce_scalar(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="scalar token must be str"):
        classify_scalar(bad)  # type: ignore[arg-type]


def test_scalar_kind_values() -> None:
    assert [k.value for k in ScalarKind] == ["null", "bool", "int", "decimal", "string"]
