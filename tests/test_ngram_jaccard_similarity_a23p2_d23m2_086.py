import pytest

from repo_ready.ngram_jaccard_similarity_a23p2_d23m2_086 import (
    char_jaccard,
    char_ngrams,
    jaccard,
    normalize_text,
    token_jaccard,
    token_ngrams,
    tokenize,
)


def test_normalize_text_folds_case_width_and_whitespace() -> None:
    assert normalize_text("  Hello\t\nWORLD  ") == "hello world"
    assert normalize_text("ＡＢＣ") == "abc"
    assert normalize_text("Straße") == "strasse"
    assert normalize_text("") == ""
    assert normalize_text(" \n\t ") == ""


def test_normalize_text_unifies_composed_and_decomposed_forms() -> None:
    assert normalize_text("café") == normalize_text("café") == "café"


def test_tokenize_drops_punctuation() -> None:
    assert tokenize("Hello, world! It's 2024.") == ["hello", "world", "it", "s", "2024"]
    assert tokenize("...!?") == []


def test_char_ngrams_happy_path() -> None:
    assert char_ngrams("Abcd", 2) == frozenset({"ab", "bc", "cd"})
    assert char_ngrams("a b", 2) == frozenset({"a ", " b"})
    assert char_ngrams("aaaa", 2) == frozenset({"aa"})


def test_char_ngrams_default_is_trigrams() -> None:
    assert char_ngrams("abcd") == frozenset({"abc", "bcd"})


def test_char_ngrams_short_and_empty_text() -> None:
    assert char_ngrams("ab", 3) == frozenset({"ab"})
    assert char_ngrams("abc", 3) == frozenset({"abc"})
    assert char_ngrams("", 3) == frozenset()
    assert char_ngrams("   ", 1) == frozenset()


def test_token_ngrams_happy_path() -> None:
    assert token_ngrams("The cat sat", 2) == frozenset({("the", "cat"), ("cat", "sat")})
    assert token_ngrams("a b a", 1) == frozenset({("a",), ("b",)})


def test_token_ngrams_short_and_empty_text() -> None:
    assert token_ngrams("only two", 3) == frozenset({("only", "two")})
    assert token_ngrams("", 2) == frozenset()
    assert token_ngrams("!!!", 1) == frozenset()


def test_jaccard_scores() -> None:
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard(set(), {"b"}) == 0.0
    assert jaccard(set(), frozenset()) == 1.0


def test_jaccard_is_symmetric() -> None:
    left, right = {"a", "b", "c"}, {"b", "c", "d", "e"}
    assert jaccard(left, right) == jaccard(right, left) == pytest.approx(2 / 5)


def test_char_jaccard() -> None:
    assert char_jaccard("Night", "nacht", 2) == pytest.approx(1 / 7)
    assert char_jaccard("Hello  World", "hello world") == 1.0
    assert char_jaccard("abc", "xyz") == 0.0
    assert char_jaccard("", "") == 1.0
    assert char_jaccard("ab", "cd") == 0.0


def test_token_jaccard() -> None:
    assert token_jaccard("the cat sat", "the dog sat") == pytest.approx(2 / 4)
    assert token_jaccard("The cat sat", "the cat sat on", 2) == pytest.approx(2 / 3)
    assert token_jaccard("Hello, world!", "hello world") == 1.0
    assert token_jaccard("", "") == 1.0
    assert token_jaccard("", "word") == 0.0


def test_results_are_deterministic() -> None:
    text_a, text_b = "Repeatable results matter", "results that repeat matter"
    first = (char_jaccard(text_a, text_b), token_jaccard(text_a, text_b, 2))
    for _ in range(5):
        assert (char_jaccard(text_a, text_b), token_jaccard(text_a, text_b, 2)) == first


@pytest.mark.parametrize("bad_n", [0, -1])
def test_non_positive_n_raises_value_error(bad_n: int) -> None:
    with pytest.raises(ValueError, match="n must be >= 1"):
        char_ngrams("abc", bad_n)
    with pytest.raises(ValueError, match="n must be >= 1"):
        token_ngrams("abc", bad_n)
    with pytest.raises(ValueError, match="n must be >= 1"):
        char_jaccard("abc", "abd", bad_n)
    with pytest.raises(ValueError, match="n must be >= 1"):
        token_jaccard("abc", "abd", bad_n)


@pytest.mark.parametrize("bad_n", [True, 2.0, "2", None])
def test_non_int_n_raises_type_error(bad_n: object) -> None:
    with pytest.raises(TypeError, match="n must be an int"):
        char_ngrams("abc", bad_n)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n must be an int"):
        token_ngrams("abc", bad_n)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_text", [None, 123, b"bytes", ["a"]])
def test_non_str_text_raises_type_error(bad_text: object) -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        normalize_text(bad_text)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a str"):
        tokenize(bad_text)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a str"):
        char_ngrams(bad_text)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a str"):
        token_ngrams(bad_text)  # type: ignore[arg-type]


def test_similarity_rejects_non_str_arguments() -> None:
    with pytest.raises(TypeError, match="left must be a str"):
        char_jaccard(1, "a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="right must be a str"):
        token_jaccard("a", None)  # type: ignore[arg-type]


def test_jaccard_rejects_non_set_arguments() -> None:
    with pytest.raises(TypeError, match="left must be a set"):
        jaccard(["a"], {"a"})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="right must be a set"):
        jaccard({"a"}, "a")  # type: ignore[arg-type]
