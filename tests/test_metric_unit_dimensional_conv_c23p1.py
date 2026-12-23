from decimal import Decimal

import pytest

from repo_ready.metric_unit_dimensional_conv_c23p1 import (
    ConversionError,
    Dimension,
    DimensionMismatchError,
    InvalidValueError,
    UnknownUnitError,
    convert,
    dimension_of,
    supported_units,
)


class TestLinearHappyPaths:
    @pytest.mark.parametrize(
        ("value", "from_unit", "to_unit", "expected"),
        [
            ("1", "km", "m", "1000"),
            ("1", "m", "cm", "100"),
            ("1", "m", "mm", "1000"),
            ("1", "cm", "mm", "10"),
            ("1", "mm", "m", "0.001"),
            ("2.5", "km", "cm", "250000"),
            ("1", "t", "kg", "1000"),
            ("2.5", "kg", "g", "2500"),
            ("1", "g", "mg", "1000"),
            ("1", "kg", "mg", "1000000"),
            ("1", "t", "mg", "1000000000"),
        ],
    )
    def test_exact_factor_conversions(
        self, value: str, from_unit: str, to_unit: str, expected: str
    ) -> None:
        assert convert(value, from_unit, to_unit) == Decimal(expected)

    def test_identity_conversion_keeps_value(self) -> None:
        assert convert("12.5", "kg", "kg") == Decimal("12.5")
        assert convert("-3", "m", "m") == Decimal("-3")

    def test_zero_converts_to_zero_in_every_linear_unit(self) -> None:
        assert convert("0", "km", "mm") == 0
        assert convert("0", "t", "mg") == 0

    def test_negative_linear_values_are_allowed(self) -> None:
        assert convert("-1.5", "km", "m") == Decimal("-1500")

    def test_no_binary_float_drift(self) -> None:
        # 0.1 + 0.2 style drift must not appear with Decimal factors.
        assert convert("0.1", "m", "cm") == Decimal("10")
        assert convert("0.3", "m", "mm") == Decimal("300")

    def test_scientific_notation_string(self) -> None:
        assert convert("1e3", "m", "km") == Decimal("1")
        assert convert("1e30", "km", "mm") == Decimal("1e36")

    def test_decimal_and_int_inputs(self) -> None:
        assert convert(Decimal("1.25"), "km", "m") == Decimal("1250")
        assert convert(7, "m", "mm") == Decimal("7000")

    def test_whitespace_around_numeric_string_is_ignored(self) -> None:
        assert convert("  4 ", "m", "cm") == Decimal("400")

    def test_result_is_decimal(self) -> None:
        assert isinstance(convert("1", "m", "cm"), Decimal)


class TestTemperature:
    @pytest.mark.parametrize(
        ("value", "from_unit", "to_unit", "expected"),
        [
            ("0", "C", "F", "32"),
            ("100", "C", "F", "212"),
            ("-40", "C", "F", "-40"),
            ("32", "F", "C", "0"),
            ("212", "F", "C", "100"),
            ("-40", "F", "C", "-40"),
            ("98.6", "F", "C", "37"),
            ("0", "C", "K", "273.15"),
            ("273.15", "K", "C", "0"),
            ("-273.15", "C", "K", "0"),
            ("0", "K", "C", "-273.15"),
            ("32", "F", "K", "273.15"),
            ("273.15", "K", "F", "32"),
            ("300", "K", "K", "300"),
            ("25", "C", "C", "25"),
        ],
    )
    def test_scale_conversions(
        self, value: str, from_unit: str, to_unit: str, expected: str
    ) -> None:
        assert convert(value, from_unit, to_unit) == Decimal(expected)

    def test_case_insensitive_scale_symbols(self) -> None:
        assert convert("100", "c", "f") == Decimal("212")
        assert convert("212", "F", "k") == Decimal("373.15")

    def test_fahrenheit_round_trip_is_stable(self) -> None:
        kelvin = convert("100", "F", "K")
        back = convert(kelvin, "K", "F")
        assert back.quantize(Decimal("0.0000000001")) == Decimal("100")

    def test_fahrenheit_to_kelvin_is_deterministic(self) -> None:
        first = convert("71", "F", "K")
        second = convert("71", "F", "K")
        assert first == second


class TestDeterminism:
    def test_repeated_calls_return_equal_results(self) -> None:
        results = {convert("3.3", "km", "mm") for _ in range(5)}
        assert results == {Decimal("3300000")}

    def test_supported_units_are_sorted_and_stable(self) -> None:
        units = supported_units()
        assert units == tuple(sorted(units))
        assert units == supported_units()
        assert set(units) == {"C", "F", "K", "cm", "g", "kg", "km", "m", "mg", "mm", "t"}

    @pytest.mark.parametrize(
        ("symbol", "dimension"),
        [
            ("km", Dimension.LENGTH),
            ("mm", Dimension.LENGTH),
            ("t", Dimension.MASS),
            ("mg", Dimension.MASS),
            ("c", Dimension.TEMPERATURE),
            ("K", Dimension.TEMPERATURE),
        ],
    )
    def test_dimension_of(self, symbol: str, dimension: Dimension) -> None:
        assert dimension_of(symbol) is dimension


class TestDimensionMismatch:
    @pytest.mark.parametrize(
        ("from_unit", "to_unit"),
        [
            ("m", "kg"),
            ("g", "cm"),
            ("C", "m"),
            ("K", "g"),
            ("F", "mm"),
        ],
    )
    def test_incompatible_dimensions_are_rejected(
        self, from_unit: str, to_unit: str
    ) -> None:
        with pytest.raises(DimensionMismatchError):
            convert("1", from_unit, to_unit)


class TestUnknownUnits:
    @pytest.mark.parametrize("unit", ["parsec", "", "  ", "kilogram", "lb"])
    def test_unknown_symbol_raises(self, unit: str) -> None:
        with pytest.raises(UnknownUnitError):
            convert("1", unit, "m")
        with pytest.raises(UnknownUnitError):
            convert("1", "m", unit)

    def test_non_string_unit_raises(self) -> None:
        with pytest.raises(UnknownUnitError):
            convert("1", None, "m")  # type: ignore[arg-type]

    def test_dimension_of_unknown_raises(self) -> None:
        with pytest.raises(UnknownUnitError):
            dimension_of("furlong")


class TestInvalidValues:
    @pytest.mark.parametrize("value", ["abc", "", "   ", "1.2.3", "m"])
    def test_malformed_string_raises(self, value: str) -> None:
        with pytest.raises(InvalidValueError):
            convert(value, "m", "cm")

    @pytest.mark.parametrize("value", ["NaN", "nan", "inf", "-Infinity", "sNaN"])
    def test_non_finite_values_raise(self, value: str) -> None:
        with pytest.raises(InvalidValueError):
            convert(value, "m", "cm")

    def test_non_finite_decimal_raises(self) -> None:
        with pytest.raises(InvalidValueError):
            convert(Decimal("Infinity"), "kg", "g")

    @pytest.mark.parametrize("value", [1.5, 0.0, float("nan")])
    def test_float_is_rejected_for_exactness(self, value: float) -> None:
        with pytest.raises(InvalidValueError):
            convert(value, "m", "cm")

    @pytest.mark.parametrize("value", [True, False])
    def test_bool_is_rejected(self, value: bool) -> None:
        with pytest.raises(InvalidValueError):
            convert(value, "m", "cm")

    def test_none_value_is_rejected(self) -> None:
        with pytest.raises(InvalidValueError):
            convert(None, "m", "cm")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("value", "unit"),
        [("-273.16", "C"), ("-460", "F"), ("-1", "K")],
    )
    def test_below_absolute_zero_raises(self, value: str, unit: str) -> None:
        with pytest.raises(InvalidValueError):
            convert(value, unit, "K")

    def test_below_absolute_zero_as_target_source_raises(self) -> None:
        with pytest.raises(InvalidValueError):
            convert("-1", "K", "C")


class TestErrorHierarchy:
    @pytest.mark.parametrize(
        "error",
        [DimensionMismatchError, UnknownUnitError, InvalidValueError],
    )
    def test_all_errors_derive_from_conversion_error(self, error: type) -> None:
        assert issubclass(error, ConversionError)
        assert issubclass(ConversionError, ValueError)

    def test_mismatch_message_names_both_units(self) -> None:
        with pytest.raises(DimensionMismatchError, match="g.*cm"):
            convert("1", "g", "cm")
