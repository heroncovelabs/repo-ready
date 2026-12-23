import itertools

import pytest

from repo_ready.levenshtein_bounded_distance_s23p1 import (
    levenshtein_distance,
    levenshtein_similarity,
)


def _reference_distance(a: str, b: str) -> int:
    """Plain full-matrix Levenshtein used as an oracle."""
    rows = [[i + j if i == 0 or j == 0 else 0 for j in range(len(b) + 1)]
            for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            rows[i][j] = min(
                rows[i - 1][j] + 1,
                rows[i][j - 1] + 1,
                rows[i - 1][j - 1] + cost,
            )
    return rows[-1][-1]


# --- exact distance: happy paths -------------------------------------------

@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "abc", 0),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("intention", "execution", 5),
        ("abc", "abd", 1),  # substitution
        ("abc", "abcd", 1),  # insertion
        ("abcd", "abc", 1),  # deletion
        ("ab", "ba", 2),  # transposition costs two edits
        ("Hello", "hello", 1),  # case-sensitive
        ("café", "cafe", 1),
    ],
)
def test_known_distances(a: str, b: str, expected: int) -> None:
    assert levenshtein_distance(a, b) == expected


def test_symmetry_on_fixed_pairs() -> None:
    pairs = [("kitten", "sitting"), ("", "xyz"), ("abc", "cba"), ("a", "bbbb")]
    for a, b in pairs:
        assert levenshtein_distance(a, b) == levenshtein_distance(b, a)


def test_distance_is_deterministic_across_calls() -> None:
    results = {levenshtein_distance("saturday", "sunday") for _ in range(20)}
    assert results == {3}


def test_matches_reference_on_exhaustive_small_alphabet() -> None:
    words = ["".join(p) for n in range(4) for p in itertools.product("ab", repeat=n)]
    for a, b in itertools.product(words, repeat=2):
        assert levenshtein_distance(a, b) == _reference_distance(a, b), (a, b)


def test_matches_reference_on_longer_mixed_strings() -> None:
    a = "the quick brown fox jumps over the lazy dog"
    b = "a quick brown dog leaps over the lazy fox!"
    assert levenshtein_distance(a, b) == _reference_distance(a, b)


# --- bounded distance: cutoff behaviour ------------------------------------

def test_bound_not_exceeded_returns_exact_value() -> None:
    assert levenshtein_distance("kitten", "sitting", max_distance=3) == 3
    assert levenshtein_distance("kitten", "sitting", max_distance=10) == 3


def test_bound_exceeded_returns_bound_plus_one() -> None:
    assert levenshtein_distance("kitten", "sitting", max_distance=2) == 3
    assert levenshtein_distance("abcdef", "uvwxyz", max_distance=1) == 2


def test_bound_zero_identical_and_different() -> None:
    assert levenshtein_distance("same", "same", max_distance=0) == 0
    assert levenshtein_distance("same", "sane", max_distance=0) == 1


def test_length_difference_shortcut() -> None:
    # Length gap alone (5) exceeds the bound (2), so no DP is needed.
    assert levenshtein_distance("a", "abcdef", max_distance=2) == 3
    assert levenshtein_distance("abcdef", "a", max_distance=2) == 3


def test_bound_with_empty_strings() -> None:
    assert levenshtein_distance("", "", max_distance=0) == 0
    assert levenshtein_distance("", "abc", max_distance=3) == 3
    assert levenshtein_distance("", "abc", max_distance=2) == 3


def test_bounded_agrees_with_reference_when_within_bound() -> None:
    words = ["".join(p) for n in range(4) for p in itertools.product("ab", repeat=n)]
    for a, b in itertools.product(words, repeat=2):
        exact = _reference_distance(a, b)
        for bound in range(exact, exact + 3):
            assert levenshtein_distance(a, b, max_distance=bound) == exact, (a, b, bound)


def test_bounded_returns_sentinel_when_exceeded_exhaustive() -> None:
    words = ["".join(p) for n in range(4) for p in itertools.product("ab", repeat=n)]
    for a, b in itertools.product(words, repeat=2):
        exact = _reference_distance(a, b)
        for bound in range(0, exact):
            assert levenshtein_distance(a, b, max_distance=bound) == bound + 1, (
                a,
                b,
                bound,
            )


def test_none_max_distance_is_unbounded() -> None:
    a = "a" * 30
    b = "b" * 30
    assert levenshtein_distance(a, b, max_distance=None) == 30


# --- similarity -------------------------------------------------------------

def test_similarity_identical_is_one() -> None:
    assert levenshtein_similarity("abc", "abc") == 1.0


def test_similarity_both_empty_is_one() -> None:
    assert levenshtein_similarity("", "") == 1.0


def test_similarity_one_empty_is_zero() -> None:
    assert levenshtein_similarity("", "abc") == 0.0
    assert levenshtein_similarity("abc", "") == 0.0


def test_similarity_known_value() -> None:
    # distance 3, longest length 7 -> 1 - 3/7
    assert levenshtein_similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)


def test_similarity_disjoint_strings_is_zero() -> None:
    assert levenshtein_similarity("abc", "xyz") == 0.0


def test_similarity_is_within_unit_interval_and_symmetric() -> None:
    pairs = [("a", "abcdef"), ("hello", "help"), ("", "x"), ("same", "same")]
    for a, b in pairs:
        score = levenshtein_similarity(a, b)
        assert 0.0 <= score <= 1.0
        assert score == levenshtein_similarity(b, a)


# --- error paths -------------------------------------------------------------

@pytest.mark.parametrize("bad", [None, 1, b"abc", ["a"]])
def test_non_string_first_argument_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="a must be a str"):
        levenshtein_distance(bad, "abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="a must be a str"):
        levenshtein_similarity(bad, "abc")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 1, b"abc"])
def test_non_string_second_argument_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="b must be a str"):
        levenshtein_distance("abc", bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="b must be a str"):
        levenshtein_similarity("abc", bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [1.0, "2", True, False])
def test_invalid_max_distance_type_raises(bad: object) -> None:
    with pytest.raises(TypeError, match="max_distance"):
        levenshtein_distance("a", "b", max_distance=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-1, -100])
def test_negative_max_distance_raises_value_error(bad: int) -> None:
    with pytest.raises(ValueError, match="max_distance must be >= 0"):
        levenshtein_distance("a", "b", max_distance=bad)


def test_error_checked_even_when_strings_identical() -> None:
    with pytest.raises(ValueError):
        levenshtein_distance("same", "same", max_distance=-1)
