"""Tests for :mod:`repo_ready.slug_stopword_compactor`."""

from __future__ import annotations

import pytest

from repo_ready.slug_stopword_compactor import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STOPWORDS,
    SlugError,
    slugify,
    slugify_many,
    tokenize,
    truncate_slug,
)

SLUG_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789-")


def test_simple_slug() -> None:
    assert slugify("Hello World") == "hello-world"


def test_punctuation_is_stripped() -> None:
    assert slugify("Hello, World! (2024)") == "hello-world-2024"
    assert slugify("a/b\\c") == "a-b-c"
    assert slugify("--leading and trailing--") == "leading-and-trailing"


def test_whitespace_collapses() -> None:
    assert slugify("  many \t\n spaces  ") == "many-spaces"


def test_accents_are_folded() -> None:
    assert slugify("Café Crème") == "cafe-creme"


def test_non_ascii_without_ascii_base_is_dropped() -> None:
    assert slugify("hello 世界 world") == "hello-world"
    assert slugify("日本語") == ""


def test_empty_and_punctuation_only_inputs() -> None:
    assert slugify("") == ""
    assert slugify("   ") == ""
    assert slugify("!!!???") == ""


def test_digits_are_kept() -> None:
    assert slugify("Version 2.0.1") == "version-2-0-1"


def test_no_trailing_hyphen_ever() -> None:
    for text in ("Hello World!", "trailing ---", "a b c ", "x"):
        slug = slugify(text)
        assert not slug.endswith("-")
        assert not slug.startswith("-")


def test_stopwords_removed() -> None:
    assert slugify("The Quick Brown Fox", stopwords={"the"}) == "quick-brown-fox"


def test_stopwords_are_case_insensitive() -> None:
    assert slugify("THE the The", stopwords={"the"}) == ""


def test_stopwords_match_whole_tokens_only() -> None:
    assert slugify("theatre theme", stopwords={"the"}) == "theatre-theme"


def test_default_stopwords_opt_in() -> None:
    assert slugify("The Art of War") == "the-art-of-war"
    assert slugify("The Art of War", use_default_stopwords=True) == "art-war"


def test_default_stopwords_combined_with_extra() -> None:
    slug = slugify(
        "The Art of War and Peace",
        stopwords={"war"},
        use_default_stopwords=True,
    )
    assert slug == "art-peace"


def test_all_stopwords_yields_empty_slug() -> None:
    assert slugify("the of and", use_default_stopwords=True) == ""


def test_default_stopwords_constant_is_lowercase() -> None:
    assert DEFAULT_STOPWORDS
    assert all(word == word.lower() for word in DEFAULT_STOPWORDS)


def test_max_length_respected() -> None:
    slug = slugify("one two three four five six", max_length=12)
    assert slug == "one-two"
    assert len(slug) <= 12


def test_max_length_exact_fit_is_kept() -> None:
    assert slugify("one two", max_length=7) == "one-two"


def test_max_length_cuts_long_single_word() -> None:
    assert slugify("supercalifragilistic", max_length=5) == "super"


def test_max_length_one() -> None:
    assert slugify("abc def", max_length=1) == "a"


def test_max_length_never_leaves_trailing_hyphen() -> None:
    slug = slugify("ab cd", max_length=3)
    assert slug == "ab"
    assert not slug.endswith("-")


def test_default_max_length_is_bounded() -> None:
    slug = slugify("word " * 100)
    assert len(slug) <= DEFAULT_MAX_LENGTH
    assert not slug.endswith("-")


def test_custom_separator() -> None:
    assert slugify("Hello World", separator="_") == "hello_world"
    assert slugify("Hello World", separator="_", max_length=7) == "hello"


def test_deterministic_output() -> None:
    text = "Deterministic Output For The Same Input!"
    assert slugify(text) == slugify(text)
    assert slugify_many([text, text]) == (slugify(text), slugify(text))


def test_output_only_contains_slug_characters() -> None:
    slug = slugify("Ünïcode — Mixed_CASE 42 & symbols %$#@")
    assert set(slug) <= SLUG_CHARS


def test_tokenize_basic() -> None:
    assert tokenize("Hello, World!") == ("hello", "world")
    assert tokenize("") == ()
    assert tokenize("Café 42") == ("cafe", "42")


def test_tokenize_rejects_non_string() -> None:
    with pytest.raises(SlugError):
        tokenize(123)  # type: ignore[arg-type]


def test_truncate_slug_short_input_unchanged() -> None:
    assert truncate_slug("abc", max_length=10) == "abc"


def test_truncate_slug_word_boundary() -> None:
    assert truncate_slug("alpha-beta-gamma", max_length=11) == "alpha-beta"
    # A cut inside a word drops that whole word.
    assert truncate_slug("alpha-beta-gamma", max_length=10) == "alpha"
    assert truncate_slug("alpha-beta-gamma", max_length=6) == "alpha"


def test_truncate_slug_hard_cut() -> None:
    assert truncate_slug("abcdefgh", max_length=3) == "abc"


def test_truncate_slug_strips_trailing_separator() -> None:
    assert truncate_slug("ab-cd", max_length=3) == "ab"


def test_truncate_slug_custom_separator() -> None:
    assert truncate_slug("ab_cd_ef", max_length=6, separator="_") == "ab_cd"
    assert truncate_slug("ab_cd_ef", max_length=5, separator="_") == "ab"
    assert truncate_slug("ab_cd_ef", max_length=4, separator="_") == "ab"


def test_truncate_slug_invalid_arguments() -> None:
    with pytest.raises(SlugError):
        truncate_slug("abc", max_length=0)
    with pytest.raises(SlugError):
        truncate_slug("abc", max_length=-1)
    with pytest.raises(SlugError):
        truncate_slug("abc", max_length=True)  # type: ignore[arg-type]
    with pytest.raises(SlugError):
        truncate_slug("abc", max_length=3.5)  # type: ignore[arg-type]
    with pytest.raises(SlugError):
        truncate_slug("abc", separator="")
    with pytest.raises(SlugError):
        truncate_slug(5)  # type: ignore[arg-type]


def test_slugify_rejects_non_string_text() -> None:
    with pytest.raises(SlugError):
        slugify(None)  # type: ignore[arg-type]
    with pytest.raises(SlugError):
        slugify(b"bytes")  # type: ignore[arg-type]


def test_slugify_rejects_invalid_max_length() -> None:
    with pytest.raises(SlugError):
        slugify("abc", max_length=0)
    with pytest.raises(SlugError):
        slugify("abc", max_length=-5)
    with pytest.raises(SlugError):
        slugify("abc", max_length="10")  # type: ignore[arg-type]


def test_slugify_rejects_invalid_separator() -> None:
    with pytest.raises(SlugError):
        slugify("abc", separator="")
    with pytest.raises(SlugError):
        slugify("abc", separator=None)  # type: ignore[arg-type]


def test_slugify_rejects_invalid_stopwords() -> None:
    with pytest.raises(SlugError):
        slugify("abc", stopwords="the")  # type: ignore[arg-type]
    with pytest.raises(SlugError):
        slugify("abc", stopwords=[1, 2])  # type: ignore[list-item]
    with pytest.raises(SlugError):
        slugify("abc", stopwords=42)  # type: ignore[arg-type]


def test_slugify_accepts_generator_stopwords() -> None:
    assert slugify("one two three", stopwords=(w for w in ["two"])) == "one-three"


def test_slugify_ignores_blank_stopwords() -> None:
    assert slugify("one two", stopwords=["", "  "]) == "one-two"


def test_slugify_many_preserves_order() -> None:
    assert slugify_many(["B first", "A second"]) == ("b-first", "a-second")


def test_slugify_many_empty() -> None:
    assert slugify_many([]) == ()


def test_slugify_many_rejects_string() -> None:
    with pytest.raises(SlugError):
        slugify_many("abc")  # type: ignore[arg-type]


def test_slugify_many_rejects_non_iterable() -> None:
    with pytest.raises(SlugError):
        slugify_many(5)  # type: ignore[arg-type]


def test_slugify_many_propagates_invalid_item() -> None:
    with pytest.raises(SlugError):
        slugify_many(["ok", 3])  # type: ignore[list-item]
