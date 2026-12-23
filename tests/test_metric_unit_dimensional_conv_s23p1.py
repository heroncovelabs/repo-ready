from decimal import Decimal, localcontext

import pytest

from repo_ready.metric_unit_dimensional_conv_s23p1 import (
    IncompatibleDimensionError,
    UnknownUnitError,
    convert,
    dimension_of,
    supported_units,
)


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit", "expected"),
    [
        (1, "km", "m", Decimal("1000")),
        (Decimal("1500"), "mm", "m", Decimal("1.5")),
        ("2.5", "m", "cm", Decimal("250")),
        (1, "in", "cm", Decimal("2.54")),
        (1, "ft", "in", Decimal("12")),
        (1, "yd", "ft", Decimal("3")),
        (1, "mi", "ft", Decimal("5280")),
        (1, "mi", "km", Decimal("1.609344")),
        (Decimal("0.3048"), "m", "ft", Decimal("1")),
    ],
)
def test_length_conversions_are_exact(value, from_unit, to_unit, expected):
    assert convert(value, from_unit, to_unit) == expected


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit", "expected"),
    [
        (1, "kg", "g", Decimal("1000")),
        (1, "g", "mg", Decimal("1000")),
        (Decimal("2.5"), "t", "kg", Decimal("2500")),
        (1, "lb", "kg", Decimal("0.45359237")),
        (1, "lb", "oz", Decimal("16")),
        (1, "oz", "g", Decimal("28.349523125")),
        (Decimal("0.45359237"), "kg", "lb", Decimal("1")),
    ],
)
def test_mass_conversions_are_exact(value, from_unit, to_unit, expected):
    assert convert(value, from_unit, to_unit) == expected


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit", "expected"),
    [
        (0, "C", "K", Decimal("273.15")),
        (100, "C", "F", Decimal("212")),
        (212, "F", "C", Decimal("100")),
        (32, "F", "C", Decimal("0")),
        (Decimal("98.6"), "F", "C", Decimal("37")),
        (-40, "C", "F", Decimal("-40")),
        (-40, "F", "C", Decimal("-40")),
        (0, "K", "F", Decimal("-459.67")),
        (Decimal("373.15"), "K", "C", Decimal("100")),
    ],
)
def test_temperature_conversions(value, from_unit, to_unit, expected):
    assert convert(value, from_unit, to_unit) == expected


def test_non_terminating_result_is_rounded_once_to_fixed_precision():
    assert convert(100, "F", "C") == Decimal("37.77777777777777777777777778")
    assert convert(1, "m", "ft") == Decimal("3.280839895013123359580052493")


def test_result_independent_of_global_decimal_context():
    expected = convert(100, "F", "C")
    with localcontext() as ctx:
        ctx.prec = 5
        assert convert(100, "F", "C") == expected
        assert convert(1, "oz", "g") == Decimal("28.349523125")


def test_returns_decimal_and_is_deterministic():
    first = convert("1", "mi", "m")
    assert isinstance(first, Decimal)
    assert first == Decimal("1609.344")
    assert all(convert("1", "mi", "m") == first for _ in range(5))


@pytest.mark.parametrize("unit", ["m", "kg", "C"])
def test_same_unit_is_identity(unit):
    assert convert(Decimal("12.34"), unit, unit) == Decimal("12.34")


def test_zero_and_negative_linear_values():
    assert convert(0, "km", "mi") == 0
    assert convert(-1, "km", "m") == Decimal("-1000")


def test_string_value_with_surrounding_whitespace():
    assert convert(" 3 ", "ft", "yd") == Decimal("1")


def test_absolute_zero_is_allowed():
    assert convert(Decimal("-273.15"), "C", "K") == 0
    assert convert(Decimal("-459.67"), "F", "K") == 0


@pytest.mark.parametrize(
    ("value", "unit"),
    [(Decimal("-0.01"), "K"), (Decimal("-273.16"), "C"), (Decimal("-460"), "F")],
)
def test_below_absolute_zero_rejected(value, unit):
    with pytest.raises(ValueError, match="absolute zero"):
        convert(value, unit, "K")


@pytest.mark.parametrize(
    ("from_unit", "to_unit"),
    [("m", "kg"), ("kg", "m"), ("C", "m"), ("lb", "F"), ("K", "g")],
)
def test_incompatible_dimensions_rejected(from_unit, to_unit):
    with pytest.raises(IncompatibleDimensionError, match="cannot convert"):
        convert(1, from_unit, to_unit)


def test_incompatible_dimension_error_is_value_error():
    assert issubclass(IncompatibleDimensionError, ValueError)
    assert issubclass(UnknownUnitError, ValueError)


@pytest.mark.parametrize(
    ("from_unit", "to_unit"), [("furlong", "m"), ("m", "parsec"), ("M", "m"), ("", "m")]
)
def test_unknown_units_rejected(from_unit, to_unit):
    with pytest.raises(UnknownUnitError, match="unknown unit"):
        convert(1, from_unit, to_unit)


@pytest.mark.parametrize("value", [1.5, True, None, [1]])
def test_unsupported_value_types_rejected(value):
    with pytest.raises(TypeError, match="value must be"):
        convert(value, "m", "cm")


@pytest.mark.parametrize("value", ["abc", "", "1,5"])
def test_unparseable_strings_rejected(value):
    with pytest.raises(ValueError, match="not a valid number"):
        convert(value, "m", "cm")


@pytest.mark.parametrize("value", [Decimal("NaN"), Decimal("Infinity"), "-inf", "nan"])
def test_non_finite_values_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        convert(value, "m", "cm")


@pytest.mark.parametrize("unit", [None, 1, b"m"])
def test_non_string_units_rejected(unit):
    with pytest.raises(TypeError, match="unit must be a str"):
        convert(1, unit, "m")
    with pytest.raises(TypeError, match="unit must be a str"):
        dimension_of(unit)


def test_dimension_of():
    assert dimension_of("mi") == "length"
    assert dimension_of("oz") == "mass"
    assert dimension_of("F") == "temperature"
    with pytest.raises(UnknownUnitError):
        dimension_of("lightyear")


def test_supported_units_grouped_and_sorted():
    assert supported_units() == {
        "length": ("cm", "ft", "in", "km", "m", "mi", "mm", "yd"),
        "mass": ("g", "kg", "lb", "mg", "oz", "t"),
        "temperature": ("C", "F", "K"),
    }
