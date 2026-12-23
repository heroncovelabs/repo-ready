import pytest

from repo_ready.currency_minor_unit_ledger_s23p1 import (
    CurrencyMismatchError,
    Ledger,
    LedgerEntry,
    Money,
    allocate,
    format_money,
    minor_unit_exponent,
    parse_money,
    sum_money,
    zero,
)


# --- minor_unit_exponent ----------------------------------------------------


@pytest.mark.parametrize(
    ("code", "exponent"),
    [("USD", 2), ("EUR", 2), ("JPY", 0), ("KWD", 3), ("CLF", 4)],
)
def test_minor_unit_exponent_known_codes(code: str, exponent: int) -> None:
    assert minor_unit_exponent(code) == exponent


@pytest.mark.parametrize("code", ["usd", "US", "USDX", "", "U1D"])
def test_minor_unit_exponent_rejects_malformed_codes(code: str) -> None:
    with pytest.raises(ValueError, match="three-letter"):
        minor_unit_exponent(code)


def test_minor_unit_exponent_rejects_unknown_code() -> None:
    with pytest.raises(ValueError, match="unknown ISO-4217"):
        minor_unit_exponent("XYZ")


def test_minor_unit_exponent_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        minor_unit_exponent(840)  # type: ignore[arg-type]


# --- Money construction -----------------------------------------------------


def test_money_holds_exact_minor_units() -> None:
    money = Money("USD", 1234)
    assert money.currency == "USD"
    assert money.minor == 1234


def test_money_is_immutable_and_hashable() -> None:
    money = Money("EUR", 5)
    with pytest.raises(AttributeError):
        money.minor = 6  # type: ignore[misc]
    assert {money, Money("EUR", 5)} == {money}


@pytest.mark.parametrize("minor", [1.5, "100", None, True])
def test_money_rejects_non_integer_minor(minor: object) -> None:
    with pytest.raises(TypeError, match="minor must be an int"):
        Money("USD", minor)  # type: ignore[arg-type]


def test_money_rejects_unknown_currency() -> None:
    with pytest.raises(ValueError):
        Money("ABC", 1)


def test_zero_returns_zero_amount() -> None:
    assert zero("JPY") == Money("JPY", 0)


# --- arithmetic and comparison ---------------------------------------------


def test_add_and_subtract_same_currency() -> None:
    a = Money("USD", 150)
    b = Money("USD", 275)
    assert a + b == Money("USD", 425)
    assert a - b == Money("USD", -125)


def test_negation_and_integer_multiplication() -> None:
    a = Money("GBP", 199)
    assert -a == Money("GBP", -199)
    assert a * 3 == Money("GBP", 597)
    assert 3 * a == Money("GBP", 597)
    assert a * 0 == zero("GBP")


@pytest.mark.parametrize("factor", [1.5, True, "2"])
def test_multiplication_rejects_non_integer_factor(factor: object) -> None:
    with pytest.raises(TypeError, match="factor must be an int"):
        Money("USD", 100) * factor  # type: ignore[operator]


def test_cross_currency_arithmetic_is_rejected() -> None:
    usd = Money("USD", 100)
    eur = Money("EUR", 100)
    with pytest.raises(CurrencyMismatchError, match="USD with EUR"):
        usd + eur
    with pytest.raises(CurrencyMismatchError):
        usd - eur
    with pytest.raises(CurrencyMismatchError):
        usd < eur


def test_currency_mismatch_is_value_error() -> None:
    assert issubclass(CurrencyMismatchError, ValueError)


def test_arithmetic_with_non_money_is_rejected() -> None:
    with pytest.raises(TypeError, match="expected Money"):
        Money("USD", 1) + 1  # type: ignore[operator]


def test_comparisons_same_currency() -> None:
    small = Money("USD", 1)
    big = Money("USD", 2)
    assert small < big
    assert small <= big
    assert big > small
    assert big >= small
    assert small <= Money("USD", 1)
    assert small >= Money("USD", 1)


def test_equality_distinguishes_currency() -> None:
    assert Money("USD", 100) != Money("EUR", 100)
    assert Money("USD", 100) == Money("USD", 100)


def test_sorting_same_currency_is_deterministic() -> None:
    amounts = [Money("USD", 3), Money("USD", -1), Money("USD", 2)]
    assert [m.minor for m in sorted(amounts)] == [-1, 2, 3]


# --- parse_money ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "currency", "minor"),
    [
        ("12.34", "USD", 1234),
        ("12", "USD", 1200),
        ("12.5", "USD", 1250),
        ("-0.01", "USD", -1),
        ("+3.10", "EUR", 310),
        ("  7.00  ", "USD", 700),
        ("1000", "JPY", 1000),
        ("1000.000", "JPY", 1000),
        ("1.234", "KWD", 1234),
        ("0.0001", "CLF", 1),
        ("0", "USD", 0),
        ("-0", "USD", 0),
    ],
)
def test_parse_money_happy_paths(text: str, currency: str, minor: int) -> None:
    assert parse_money(text, currency) == Money(currency, minor)


def test_parse_money_handles_large_values_exactly() -> None:
    assert parse_money("12345678901234567890.99", "USD").minor == 1234567890123456789099


@pytest.mark.parametrize(
    ("text", "currency"),
    [("1.001", "USD"), ("1.5", "JPY"), ("0.0001", "KWD")],
)
def test_parse_money_rejects_excess_precision(text: str, currency: str) -> None:
    with pytest.raises(ValueError, match="fractional digits"):
        parse_money(text, currency)


@pytest.mark.parametrize("text", ["", "abc", "1.", ".5", "1,000", "1e3", "--1", "NaN", "1. 5"])
def test_parse_money_rejects_malformed_text(text: str) -> None:
    with pytest.raises(ValueError, match="invalid decimal amount"):
        parse_money(text, "USD")


def test_parse_money_rejects_non_string_amount() -> None:
    with pytest.raises(TypeError, match="amount must be a str"):
        parse_money(1.25, "USD")  # type: ignore[arg-type]


def test_parse_money_rejects_unknown_currency() -> None:
    with pytest.raises(ValueError, match="unknown"):
        parse_money("1.00", "ZZZ")


# --- format_money -----------------------------------------------------------


@pytest.mark.parametrize(
    ("money", "expected"),
    [
        (Money("USD", 1234), "USD 12.34"),
        (Money("USD", 5), "USD 0.05"),
        (Money("USD", -5), "USD -0.05"),
        (Money("USD", 0), "USD 0.00"),
        (Money("JPY", -1500), "JPY -1500"),
        (Money("KWD", 1), "KWD 0.001"),
        (Money("CLF", 12345), "CLF 1.2345"),
    ],
)
def test_format_money(money: Money, expected: str) -> None:
    assert format_money(money) == expected
    assert str(money) == expected


def test_format_parse_round_trip() -> None:
    for minor in (-100001, -1, 0, 1, 99, 100, 123456):
        money = Money("BHD", minor)
        text = format_money(money).split(" ", 1)[1]
        assert parse_money(text, "BHD") == money


def test_format_money_rejects_non_money() -> None:
    with pytest.raises(TypeError):
        format_money(12.34)  # type: ignore[arg-type]


# --- sum_money --------------------------------------------------------------


def test_sum_money_same_currency() -> None:
    amounts = [Money("EUR", 10), Money("EUR", 20), Money("EUR", -5)]
    assert sum_money(amounts, "EUR") == Money("EUR", 25)


def test_sum_money_empty_is_zero() -> None:
    assert sum_money([], "USD") == zero("USD")


def test_sum_money_rejects_mixed_currencies() -> None:
    with pytest.raises(CurrencyMismatchError):
        sum_money([Money("EUR", 10), Money("USD", 10)], "EUR")


# --- allocate ---------------------------------------------------------------


def test_allocate_even_split_with_remainder() -> None:
    shares = allocate(Money("USD", 100), [1, 1, 1])
    assert [s.minor for s in shares] == [34, 33, 33]
    assert sum_money(shares, "USD") == Money("USD", 100)


def test_allocate_weighted() -> None:
    # 7 * 3/10 = 2.1, 7 * 7/10 = 4.9 -> the 0.9 remainder wins.
    shares = allocate(Money("USD", 7), [3, 7])
    assert [s.minor for s in shares] == [2, 5]


def test_allocate_ties_go_to_earliest_share() -> None:
    # 5 * 3/10 = 1.5, 5 * 7/10 = 3.5 -> equal remainders, first share wins.
    shares = allocate(Money("USD", 5), [3, 7])
    assert [s.minor for s in shares] == [2, 3]


def test_allocate_largest_remainder_wins() -> None:
    # 10 * 1/6 = 1.67, 10 * 2/6 = 3.33, 10 * 3/6 = 5.0 -> the 0.67 remainder wins.
    shares = allocate(Money("EUR", 10), [1, 2, 3])
    assert [s.minor for s in shares] == [2, 3, 5]


def test_allocate_negative_amount_mirrors_positive() -> None:
    shares = allocate(Money("USD", -100), [1, 1, 1])
    assert [s.minor for s in shares] == [-34, -33, -33]


def test_allocate_with_zero_ratio_and_zero_amount() -> None:
    assert [s.minor for s in allocate(Money("JPY", 7), [0, 1])] == [0, 7]
    assert [s.minor for s in allocate(zero("JPY"), [1, 2])] == [0, 0]


def test_allocate_is_deterministic() -> None:
    first = allocate(Money("KWD", 1001), [2, 3, 5, 7])
    second = allocate(Money("KWD", 1001), [2, 3, 5, 7])
    assert first == second
    assert sum(s.minor for s in first) == 1001


@pytest.mark.parametrize(
    ("ratios", "error", "message"),
    [
        ([], ValueError, "must not be empty"),
        ([0, 0], ValueError, "must not all be zero"),
        ([1, -1], ValueError, "non-negative"),
        ([1, 1.5], TypeError, "ratio must be an int"),
        ([True], TypeError, "ratio must be an int"),
    ],
)
def test_allocate_rejects_invalid_ratios(
    ratios: list[object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        allocate(Money("USD", 100), ratios)  # type: ignore[arg-type]


def test_allocate_rejects_non_money() -> None:
    with pytest.raises(TypeError):
        allocate(100, [1])  # type: ignore[arg-type]


# --- Ledger -----------------------------------------------------------------


def test_ledger_post_records_entry() -> None:
    ledger = Ledger()
    entry = ledger.post("cash", Money("USD", 500), "opening")
    assert entry == LedgerEntry("cash", Money("USD", 500), "opening")
    assert ledger.entries == [entry]


def test_ledger_balance_per_currency() -> None:
    ledger = Ledger()
    ledger.post("cash", Money("USD", 500))
    ledger.post("cash", Money("USD", -125))
    ledger.post("cash", Money("EUR", 300))
    assert ledger.balance("cash", "USD") == Money("USD", 375)
    assert ledger.balance("cash", "EUR") == Money("EUR", 300)
    assert ledger.balance("cash", "JPY") == zero("JPY")
    assert ledger.balance("unused", "USD") == zero("USD")


def test_ledger_balance_rejects_invalid_account_and_currency() -> None:
    ledger = Ledger()
    with pytest.raises(ValueError, match="non-empty"):
        ledger.balance("", "USD")
    with pytest.raises(ValueError, match="unknown ISO-4217"):
        ledger.balance("cash", "XYZ")


def test_ledger_balances_are_sorted_and_deterministic() -> None:
    ledger = Ledger()
    ledger.post("zeta", Money("USD", 1))
    ledger.post("alpha", Money("JPY", 10))
    ledger.post("alpha", Money("EUR", 2))
    ledger.post("zeta", Money("USD", 4))
    balances = ledger.balances()
    assert list(balances) == ["alpha", "zeta"]
    assert list(balances["alpha"]) == ["EUR", "JPY"]
    assert balances == {
        "alpha": {"EUR": Money("EUR", 2), "JPY": Money("JPY", 10)},
        "zeta": {"USD": Money("USD", 5)},
    }


def test_ledger_empty_balances() -> None:
    assert Ledger().balances() == {}


def test_ledger_transfer_is_balanced() -> None:
    ledger = Ledger()
    debit, credit = ledger.transfer("cash", "savings", Money("USD", 250), "move")
    assert debit == LedgerEntry("cash", Money("USD", -250), "move")
    assert credit == LedgerEntry("savings", Money("USD", 250), "move")
    assert ledger.balance("cash", "USD") + ledger.balance("savings", "USD") == zero("USD")


@pytest.mark.parametrize(
    ("source", "destination", "amount", "message"),
    [
        ("cash", "cash", Money("USD", 1), "must differ"),
        ("cash", "savings", Money("USD", 0), "must be positive"),
        ("cash", "savings", Money("USD", -1), "must be positive"),
        ("cash", "  ", Money("USD", 1), "non-empty"),
        ("", "savings", Money("USD", 1), "non-empty"),
    ],
)
def test_ledger_transfer_rejects_invalid_input_without_side_effects(
    source: str, destination: str, amount: Money, message: str
) -> None:
    ledger = Ledger()
    with pytest.raises(ValueError, match=message):
        ledger.transfer(source, destination, amount)
    assert ledger.entries == []


def test_ledger_transfer_rejects_non_money() -> None:
    with pytest.raises(TypeError):
        Ledger().transfer("a", "b", 100)  # type: ignore[arg-type]


@pytest.mark.parametrize("account", ["", "   ", None, 7])
def test_ledger_post_rejects_invalid_account(account: object) -> None:
    ledger = Ledger()
    with pytest.raises(ValueError, match="non-empty"):
        ledger.post(account, Money("USD", 1))  # type: ignore[arg-type]
    assert ledger.entries == []


def test_ledger_post_rejects_invalid_amount_and_memo() -> None:
    ledger = Ledger()
    with pytest.raises(TypeError, match="amount must be Money"):
        ledger.post("cash", 100)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="memo must be a str"):
        ledger.post("cash", Money("USD", 1), memo=5)  # type: ignore[arg-type]
    assert ledger.entries == []
