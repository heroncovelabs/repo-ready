from __future__ import annotations

import pytest

from repo_ready.ngram_jaccard_similarity_a23p1 import (
    char_jaccard,
    char_ngrams,
    jaccard,
    normalize_text,
    token_jaccard,
    token_ngrams,
    tokenize,
)


# --- normalize_text / tokenize ---------------------------------------------


def test_normalize_text_folds_case_and_collapses_whitespace() -> None:
    assert normalize_text("  Hello\t\n  WORLD  ") == "hello world"


def test_normalize_text_applies_nfkc_and_casefold() -> None:
    # Fullwidth letters fold to ASCII; German sharp s case-folds to "ss".
    assert normalize_text("ＡＢＣ") == "abc"
    assert normalize_text("Straße") == "strasse"


def test_normalize_text_empty_and_whitespace_only() -> None:
    assert normalize_text("") == ""
    assert normalize_text(" \t\n ") == ""


def test_tokenize_strips_punctuation_and_keeps_order() -> None:
    assert tokenize("Hello, world! Hello again.") == (
        "hello",
        "world",
        "hello",
        "again",
    )


def test_tokenize_empty_and_punctuation_only() -> None:
    assert tokenize("") == ()
    assert tokenize("!?. ,;") == ()


# --- char_ngrams -------------------------------------------------------------


def test_char_ngrams_default_trigrams() -> None:
    assert char_ngrams("abcd") == frozenset({"abc", "bcd"})


def test_char_ngrams_deduplicates() -> None:
    assert char_ngrams("aaaa", 2) == frozenset({"aa"})


def test_char_ngrams_normalizes_before_slicing() -> None:
    assert char_ngrams("A  B", 2) == char_ngrams("a b", 2) == frozenset({"a ", " b"})


def test_char_ngrams_unigrams() -> None:
    assert char_ngrams("abca", 1) == frozenset({"a", "b", "c"})


def test_char_ngrams_short_text_is_single_gram() -> None:
    assert char_ngrams("ab", 3) == frozenset({"ab"})


def test_char_ngrams_length_equal_to_n() -> None:
    assert char_ngrams("abc", 3) == frozenset({"abc"})


def test_char_ngrams_empty_text() -> None:
    assert char_ngrams("") == frozenset()
    assert char_ngrams("   ") == frozenset()


# --- token_ngrams ------------------------------------------------------------


def test_token_ngrams_default_unigrams() -> None:
    assert token_ngrams("the cat the dog") == frozenset(
        {("the",), ("cat",), ("dog",)}
    )


def test_token_ngrams_bigrams() -> None:
    assert token_ngrams("The quick, brown fox", 2) == frozenset(
        {("the", "quick"), ("quick", "brown"), ("brown", "fox")}
    )


def test_token_ngrams_short_text_is_single_gram() -> None:
    assert token_ngrams("hello world", 3) == frozenset({("hello", "world")})


def test_token_ngrams_empty_text() -> None:
    assert token_ngrams("") == frozenset()
    assert token_ngrams("...", 2) == frozenset()


# --- jaccard -----------------------------------------------------------------


def test_jaccard_partial_overlap() -> None:
    assert jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)


def test_jaccard_identical_and_disjoint() -> None:
    assert jaccard({"a", "b"}, frozenset({"a", "b"})) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_both_empty_is_one() -> None:
    assert jaccard(set(), frozenset()) == 1.0


def test_jaccard_one_empty_is_zero() -> None:
    assert jaccard(set(), {"a"}) == 0.0
    assert jaccard({"a"}, set()) == 0.0


def test_jaccard_is_symmetric() -> None:
    left, right = {1, 2, 3, 4}, {3, 4, 5}
    assert jaccard(left, right) == jaccard(right, left) == pytest.approx(2 / 5)


@pytest.mark.parametrize("bad", [[1, 2], (1, 2), "ab", {"a": 1}, None])
def test_jaccard_rejects_non_sets(bad: object) -> None:
    with pytest.raises(TypeError, match="left must be a set"):
        jaccard(bad, {1})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="right must be a set"):
        jaccard({1}, bad)  # type: ignore[arg-type]


# --- char_jaccard / token_jaccard -------------------------------------------


def test_char_jaccard_known_value() -> None:
    # {"abc","bcd"} vs {"bcd","cde"} -> 1 shared of 3 total.
    assert char_jaccard("abcd", "bcde") == pytest.approx(1 / 3)


def test_char_jaccard_ignores_case_and_whitespace() -> None:
    assert char_jaccard("Hello   World", "hello world") == 1.0


def test_char_jaccard_disjoint_and_empty() -> None:
    assert char_jaccard("abc", "xyz") == 0.0
    assert char_jaccard("", "") == 1.0
    assert char_jaccard("", "abc") == 0.0


def test_char_jaccard_short_texts_compare_meaningfully() -> None:
    assert char_jaccard("ab", "cd") == 0.0
    assert char_jaccard("ab", "AB") == 1.0


def test_token_jaccard_known_value() -> None:
    # {the, cat, sat} vs {the, cat, ran} -> 2 shared of 4 total.
    assert token_jaccard("The cat sat", "the cat ran") == pytest.approx(0.5)


def test_token_jaccard_ignores_punctuation_and_order() -> None:
    assert token_jaccard("cat, dog!", "dog cat") == 1.0


def test_token_jaccard_bigrams_are_order_sensitive() -> None:
    assert token_jaccard("cat dog", "dog cat", 2) == 0.0


def test_similarity_is_deterministic_across_calls() -> None:
    results = {char_jaccard("repository ready", "repo readiness", 2) for _ in range(5)}
    assert len(results) == 1
    assert 0.0 < results.pop() < 1.0


# --- invalid input -----------------------------------------------------------


@pytest.mark.parametrize("func", [normalize_text, tokenize, char_ngrams, token_ngrams])
@pytest.mark.parametrize("bad", [None, 3, b"bytes", ["a"]])
def test_text_functions_reject_non_str(func, bad: object) -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        func(bad)


@pytest.mark.parametrize("func", [char_jaccard, token_jaccard])
def test_pairwise_functions_reject_non_str(func) -> None:
    with pytest.raises(TypeError, match="left must be a str"):
        func(None, "a")
    with pytest.raises(TypeError, match="right must be a str"):
        func("a", 1)


@pytest.mark.parametrize("func", [char_ngrams, token_ngrams])
@pytest.mark.parametrize("bad", [0, -1])
def test_ngram_functions_reject_non_positive_n(func, bad: int) -> None:
    with pytest.raises(ValueError, match="n must be >= 1"):
        func("abc", bad)


@pytest.mark.parametrize("func", [char_ngrams, token_ngrams])
@pytest.mark.parametrize("bad", [True, 2.0, "2", None])
def test_ngram_functions_reject_non_int_n(func, bad: object) -> None:
    with pytest.raises(TypeError, match="n must be an int"):
        func("abc", bad)


@pytest.mark.parametrize("func", [char_jaccard, token_jaccard])
def test_pairwise_functions_validate_n(func) -> None:
    with pytest.raises(ValueError, match="n must be >= 1"):
        func("a", "b", 0)
    with pytest.raises(TypeError, match="n must be an int"):
        func("a", "b", 1.5)
