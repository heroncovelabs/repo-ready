import pytest

from repo_ready.currency_minor_unit_ledger_a23p2 import (
    CURRENCY_EXPONENTS,
    CurrencyMismatchError,
    Ledger,
    LedgerEntry,
    Money,
    allocate,
    minor_unit_exponent,
    parse_money,
)


# --- minor_unit_exponent -------------------------------------------------


@pytest.mark.parametrize(
    "currency, exponent",
    [("USD", 2), ("EUR", 2), ("JPY", 0), ("KRW", 0), ("KWD", 3), ("BHD", 3)],
)
def test_minor_unit_exponent_known_codes(currency: str, exponent: int) -> None:
    assert minor_unit_exponent(currency) == exponent


def test_exponents_table_is_well_formed() -> None:
    for code, exponent in CURRENCY_EXPONENTS.items():
        assert len(code) == 3 and code.isupper()
        assert exponent in (0, 2, 3)


@pytest.mark.parametrize("code", ["usd", "US", "USDX", "", "U$D", " USD"])
def test_minor_unit_exponent_rejects_malformed_codes(code: str) -> None:
    with pytest.raises(ValueError, match="three uppercase letters"):
        minor_unit_exponent(code)


def test_minor_unit_exponent_rejects_unknown_code() -> None:
    with pytest.raises(ValueError, match="unsupported currency"):
        minor_unit_exponent("XYZ")


@pytest.mark.parametrize("code", [None, 840, b"USD"])
def test_minor_unit_exponent_rejects_non_string(code: object) -> None:
    with pytest.raises(TypeError):
        minor_unit_exponent(code)  # type: ignore[arg-type]


# --- Money construction ----------------------------------------------------


def test_money_holds_exact_minor_units() -> None:
    money = Money(1234, "USD")
    assert money.minor == 1234
    assert money.currency == "USD"
    assert money.exponent == 2


def test_money_zero() -> None:
    assert Money.zero("JPY") == Money(0, "JPY")
    assert Money.zero("JPY").is_zero()
    assert not Money(1, "JPY").is_zero()


@pytest.mark.parametrize("minor", [1.5, 1.0, "100", None, True, False])
def test_money_rejects_non_int_minor(minor: object) -> None:
    with pytest.raises(TypeError, match="minor must be an int"):
        Money(minor, "USD")  # type: ignore[arg-type]


def test_money_rejects_bad_currency() -> None:
    with pytest.raises(ValueError):
        Money(1, "usd")
    with pytest.raises(ValueError):
        Money(1, "ABC")


def test_money_is_immutable_and_hashable() -> None:
    money = Money(5, "EUR")
    with pytest.raises(AttributeError):
        money.minor = 6  # type: ignore[misc]
    assert {Money(5, "EUR"), Money(5, "EUR"), Money(5, "USD")} == {
        Money(5, "EUR"),
        Money(5, "USD"),
    }


def test_equality_distinguishes_currency() -> None:
    assert Money(100, "USD") == Money(100, "USD")
    assert Money(100, "USD") != Money(100, "EUR")
    assert Money(100, "USD") != 100


# --- arithmetic ------------------------------------------------------------


def test_add_and_subtract_same_currency() -> None:
    assert Money(150, "USD") + Money(275, "USD") == Money(425, "USD")
    assert Money(150, "USD") - Money(275, "USD") == Money(-125, "USD")


def test_negation() -> None:
    assert -Money(42, "GBP") == Money(-42, "GBP")
    assert -Money(0, "GBP") == Money(0, "GBP")


def test_multiply_by_int_both_sides() -> None:
    assert Money(199, "USD") * 3 == Money(597, "USD")
    assert 3 * Money(199, "USD") == Money(597, "USD")
    assert Money(199, "USD") * 0 == Money(0, "USD")
    assert Money(199, "USD") * -2 == Money(-398, "USD")


@pytest.mark.parametrize("factor", [1.5, "2", True, None])
def test_multiply_rejects_non_int(factor: object) -> None:
    with pytest.raises(TypeError, match="factor must be an int"):
        Money(100, "USD") * factor  # type: ignore[operator]


def test_large_values_stay_exact() -> None:
    big = Money(10**30 + 1, "USD")
    assert (big + Money(1, "USD")).minor == 10**30 + 2
    assert (big * 7).minor == 7 * (10**30 + 1)


@pytest.mark.parametrize(
    "operation",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a < b,
        lambda a, b: a <= b,
        lambda a, b: a > b,
        lambda a, b: a >= b,
    ],
)
def test_cross_currency_operations_are_rejected(operation) -> None:
    with pytest.raises(CurrencyMismatchError, match="USD with EUR"):
        operation(Money(1, "USD"), Money(1, "EUR"))


def test_currency_mismatch_is_value_error() -> None:
    assert issubclass(CurrencyMismatchError, ValueError)


@pytest.mark.parametrize("other", [1, 1.0, "1", None])
def test_arithmetic_with_non_money_is_rejected(other: object) -> None:
    with pytest.raises(TypeError, match="expected Money"):
        Money(1, "USD") + other  # type: ignore[operator]
    with pytest.raises(TypeError, match="expected Money"):
        Money(1, "USD") < other  # type: ignore[operator]


def test_ordering_same_currency() -> None:
    small, large = Money(1, "JPY"), Money(2, "JPY")
    assert small < large and small <= large
    assert large > small and large >= small
    assert small <= Money(1, "JPY") and small >= Money(1, "JPY")
    assert sorted([large, small, Money(-5, "JPY")]) == [
        Money(-5, "JPY"),
        small,
        large,
    ]


# --- formatting ------------------------------------------------------------


@pytest.mark.parametrize(
    "minor, currency, expected",
    [
        (1234, "USD", "12.34"),
        (5, "USD", "0.05"),
        (0, "USD", "0.00"),
        (-1205, "USD", "-12.05"),
        (-5, "USD", "-0.05"),
        (1500, "JPY", "1500"),
        (-7, "JPY", "-7"),
        (1, "KWD", "0.001"),
        (123456, "KWD", "123.456"),
    ],
)
def test_to_decimal_string(minor: int, currency: str, expected: str) -> None:
    assert Money(minor, currency).to_decimal_string() == expected


def test_str_includes_currency() -> None:
    assert str(Money(1234, "EUR")) == "12.34 EUR"
    assert str(Money(-3, "JPY")) == "-3 JPY"


# --- parse_money -----------------------------------------------------------


@pytest.mark.parametrize(
    "text, currency, minor",
    [
        ("12.34", "USD", 1234),
        ("12.3", "USD", 1230),
        ("12", "USD", 1200),
        ("0.01", "USD", 1),
        ("-0.01", "USD", -1),
        ("+5.50", "USD", 550),
        ("  7.00  ", "USD", 700),
        ("007.10", "USD", 710),
        ("1500", "JPY", 1500),
        ("1.234", "KWD", 1234),
        ("0", "KWD", 0),
        ("-0", "USD", 0),
    ],
)
def test_parse_money_valid(text: str, currency: str, minor: int) -> None:
    assert parse_money(text, currency) == Money(minor, currency)


@pytest.mark.parametrize("minor", [0, 1, -1, 99, 100, -12345, 10**20])
@pytest.mark.parametrize("currency", ["USD", "JPY", "KWD"])
def test_parse_and_format_round_trip(minor: int, currency: str) -> None:
    money = Money(minor, currency)
    assert parse_money(money.to_decimal_string(), currency) == money


@pytest.mark.parametrize(
    "text, currency",
    [("12.345", "USD"), ("1.5", "JPY"), ("0.0001", "KWD")],
)
def test_parse_money_rejects_excess_precision(text: str, currency: str) -> None:
    with pytest.raises(ValueError, match="fractional digit"):
        parse_money(text, currency)


@pytest.mark.parametrize(
    "text", ["", "abc", "1.", ".5", "1,000.00", "1e3", "--1", "1.2.3", "$1", "1 000", "١٢"]
)
def test_parse_money_rejects_malformed_text(text: str) -> None:
    with pytest.raises(ValueError, match="invalid amount"):
        parse_money(text, "USD")


def test_parse_money_rejects_non_string_text() -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        parse_money(12.34, "USD")  # type: ignore[arg-type]


def test_parse_money_rejects_bad_currency() -> None:
    with pytest.raises(ValueError, match="unsupported currency"):
        parse_money("1.00", "XYZ")


# --- allocate --------------------------------------------------------------


def test_allocate_even_split() -> None:
    assert allocate(Money(300, "USD"), [1, 1, 1]) == (
        Money(100, "USD"),
        Money(100, "USD"),
        Money(100, "USD"),
    )


def test_allocate_distributes_remainder_to_earliest_shares() -> None:
    parts = allocate(Money(100, "USD"), [1, 1, 1])
    assert parts == (Money(34, "USD"), Money(33, "USD"), Money(33, "USD"))


def test_allocate_weighted_ratios() -> None:
    parts = allocate(Money(5, "JPY"), [3, 7])
    assert parts == (Money(2, "JPY"), Money(3, "JPY"))
    assert sum(p.minor for p in parts) == 5


def test_allocate_negative_amount_mirrors_positive() -> None:
    parts = allocate(Money(-100, "USD"), [1, 1, 1])
    assert parts == (Money(-34, "USD"), Money(-33, "USD"), Money(-33, "USD"))


def test_allocate_zero_ratio_receives_nothing() -> None:
    parts = allocate(Money(101, "USD"), [0, 1, 1])
    assert parts == (Money(0, "USD"), Money(51, "USD"), Money(50, "USD"))


def test_allocate_zero_amount_and_single_ratio() -> None:
    assert allocate(Money(0, "EUR"), [2, 3]) == (Money(0, "EUR"), Money(0, "EUR"))
    assert allocate(Money(999, "EUR"), [5]) == (Money(999, "EUR"),)


@pytest.mark.parametrize("minor", [0, 1, 7, 100, 1001, -1001, 123457])
@pytest.mark.parametrize("ratios", [[1], [1, 1], [1, 2, 3], [0, 5, 0, 1], [7, 3, 9, 11]])
def test_allocate_preserves_total(minor: int, ratios: list) -> None:
    parts = allocate(Money(minor, "USD"), ratios)
    assert len(parts) == len(ratios)
    assert sum(p.minor for p in parts) == minor
    assert all(p.currency == "USD" for p in parts)


def test_allocate_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        allocate(Money(1, "USD"), [])
    with pytest.raises(ValueError, match="non-negative"):
        allocate(Money(1, "USD"), [1, -1])
    with pytest.raises(ValueError, match="all be zero"):
        allocate(Money(1, "USD"), [0, 0])
    with pytest.raises(TypeError, match="ratio must be an int"):
        allocate(Money(1, "USD"), [1, 0.5])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="ratio must be an int"):
        allocate(Money(1, "USD"), [True, 1])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="amount must be Money"):
        allocate(100, [1])  # type: ignore[arg-type]


# --- Ledger ----------------------------------------------------------------


def test_empty_ledger() -> None:
    ledger = Ledger()
    assert ledger.entries == ()
    assert ledger.balances() == {}
    assert ledger.balance("USD") == Money(0, "USD")


def test_ledger_records_entries_in_order() -> None:
    ledger = Ledger()
    first = ledger.record(Money(1000, "USD"), "deposit")
    second = ledger.record(Money(-250, "USD"))
    assert first == LedgerEntry(Money(1000, "USD"), "deposit")
    assert second.memo == ""
    assert ledger.entries == (first, second)


def test_ledger_balances_are_per_currency_and_sorted() -> None:
    ledger = Ledger()
    ledger.record(Money(500, "USD"))
    ledger.record(Money(300, "JPY"))
    ledger.record(Money(-125, "USD"))
    ledger.record(Money(1, "EUR"))
    assert ledger.balance("USD") == Money(375, "USD")
    assert ledger.balance("JPY") == Money(300, "JPY")
    assert ledger.balance("GBP") == Money(0, "GBP")
    balances = ledger.balances()
    assert list(balances) == ["EUR", "JPY", "USD"]
    assert balances == {
        "EUR": Money(1, "EUR"),
        "JPY": Money(300, "JPY"),
        "USD": Money(375, "USD"),
    }


def test_ledger_entries_snapshot_is_not_mutable_view() -> None:
    ledger = Ledger()
    ledger.record(Money(1, "USD"))
    snapshot = ledger.entries
    ledger.record(Money(2, "USD"))
    assert len(snapshot) == 1
    assert len(ledger.entries) == 2


def test_ledger_rejects_invalid_input() -> None:
    ledger = Ledger()
    with pytest.raises(TypeError, match="amount must be Money"):
        ledger.record(100)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="memo must be a str"):
        ledger.record(Money(1, "USD"), memo=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ledger.balance("usd")
    assert ledger.entries == ()
