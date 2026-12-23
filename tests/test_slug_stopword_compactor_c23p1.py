import pytest

from repo_ready.slug_stopword_compactor_c23p1 import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STOPWORDS,
    make_slug,
)


def test_basic_slug_lowercases_and_hyphenates() -> None:
    assert make_slug("Hello World") == "hello-world"


def test_punctuation_is_stripped_and_collapsed() -> None:
    assert make_slug("Hello, World!!! -- (really?)") == "hello-world-really"


def test_leading_and_trailing_punctuation_produce_no_hyphens() -> None:
    assert make_slug("  ...Repo Ready!...  ") == "repo-ready"


def test_accents_are_folded_to_ascii() -> None:
    assert make_slug("Café Crème Ünïcode") == "cafe-creme-unicode"


def test_characters_without_ascii_equivalent_are_dropped() -> None:
    assert make_slug("漢字 abc 中文") == "abc"


def test_digits_are_kept() -> None:
    assert make_slug("Release v2.0 build 42") == "release-v2-0-build-42"


def test_underscores_and_mixed_separators_become_hyphens() -> None:
    assert make_slug("snake_case/path:name") == "snake-case-path-name"


def test_empty_string_returns_empty() -> None:
    assert make_slug("") == ""


def test_only_punctuation_returns_empty() -> None:
    assert make_slug("!!! ... ---") == ""


def test_only_non_ascii_returns_empty() -> None:
    assert make_slug("日本語") == ""


def test_default_max_length_is_sixty() -> None:
    assert DEFAULT_MAX_LENGTH == 60
    long_text = " ".join(["word"] * 30)
    slug = make_slug(long_text)
    assert len(slug) <= 60
    assert slug == "-".join(["word"] * 12)


def test_max_length_keeps_whole_words_when_possible() -> None:
    assert make_slug("alpha beta gamma", max_length=10) == "alpha-beta"


def test_max_length_exact_fit() -> None:
    assert make_slug("alpha beta", max_length=10) == "alpha-beta"


def test_max_length_truncates_single_long_word() -> None:
    assert make_slug("abcdefghij", max_length=4) == "abcd"


def test_truncation_never_leaves_trailing_hyphen() -> None:
    # "alpha-" would be the cut point; the hyphen must not survive.
    assert make_slug("alpha beta", max_length=6) == "alpha"
    assert make_slug("alpha beta", max_length=5) == "alpha"


def test_max_length_one() -> None:
    assert make_slug("abc def", max_length=1) == "a"


def test_max_length_one_with_only_separators_returns_empty() -> None:
    assert make_slug("--- !!!", max_length=1) == ""


def test_no_stopwords_by_default() -> None:
    assert make_slug("The Art of War") == "the-art-of-war"


def test_default_stopwords_are_removed() -> None:
    assert make_slug("The Art of War", stopwords=DEFAULT_STOPWORDS) == "art-war"


def test_stopwords_match_case_insensitively() -> None:
    assert make_slug("A Tale FROM the North", stopwords=["a", "FROM", "The"]) == (
        "tale-north"
    )


def test_stopwords_only_match_whole_words() -> None:
    assert make_slug("another isolate", stopwords=["an", "is"]) == (
        "another-isolate"
    )


def test_all_words_stopwords_returns_empty() -> None:
    assert make_slug("the and of", stopwords=DEFAULT_STOPWORDS) == ""


def test_empty_stopword_collection_removes_nothing() -> None:
    assert make_slug("the cat", stopwords=[]) == "the-cat"


def test_stopwords_accept_any_collection() -> None:
    assert make_slug("the cat sat", stopwords={"the"}) == "cat-sat"
    assert make_slug("the cat sat", stopwords=("sat",)) == "the-cat"


def test_stopword_removal_applies_before_length_limit() -> None:
    assert make_slug("the big cat", max_length=7, stopwords=["the"]) == "big-cat"


def test_output_is_deterministic() -> None:
    text = "Déjà Vu: The Ultimate Guide (2026 Edition)!"
    first = make_slug(text, stopwords=DEFAULT_STOPWORDS)
    for _ in range(5):
        assert make_slug(text, stopwords=DEFAULT_STOPWORDS) == first
    assert first == "deja-vu-ultimate-guide-2026-edition"


def test_output_is_ascii_lowercase_and_bounded() -> None:
    text = "Ça Va? Très bien! 123 ABC; ok-ok_ok 漢"
    for limit in range(1, 40):
        slug = make_slug(text, max_length=limit)
        assert len(slug) <= limit
        assert slug == slug.lower()
        assert slug.isascii()
        assert not slug.endswith("-")
        assert not slug.startswith("-")
        assert "--" not in slug


def test_return_type_is_str() -> None:
    assert isinstance(make_slug("x"), str)


@pytest.mark.parametrize("bad", [None, 42, b"bytes", ["a"]])
def test_non_str_text_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        make_slug(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 3.0, "10", True, False])
def test_non_int_max_length_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="max_length must be an int"):
        make_slug("abc", max_length=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1, -100])
def test_non_positive_max_length_raises_value_error(bad: int) -> None:
    with pytest.raises(ValueError, match="max_length must be at least 1"):
        make_slug("abc", max_length=bad)


@pytest.mark.parametrize("bad", [[1], ["ok", None], [b"the"]])
def test_non_str_stopwords_raise_type_error(bad: list[object]) -> None:
    with pytest.raises(TypeError, match="stopwords must contain only str"):
        make_slug("the cat", stopwords=bad)  # type: ignore[arg-type]


def test_invalid_stopwords_rejected_even_when_text_is_empty() -> None:
    with pytest.raises(TypeError):
        make_slug("", stopwords=[1])  # type: ignore[list-item]
