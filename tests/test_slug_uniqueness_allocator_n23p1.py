"""Tests for repo_ready.slug_uniqueness_allocator_n23p1."""

from __future__ import annotations

import pytest

from repo_ready.slug_uniqueness_allocator_n23p1 import (
    SlugAllocator,
    SlugError,
    allocate_slugs,
    slugify,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello World", "hello-world"),
        ("already-a-slug", "already-a-slug"),
        ("  --Hello,   World!--  ", "hello-world"),
        ("snake_case/and.dots", "snake-case-and-dots"),
        ("Version 2.0", "version-2-0"),
        ("Café Crème", "cafe-creme"),
        ("Cafe\u0301", "cafe"),
        ("İstanbul", "istanbul"),
        ("ＡＢＣ １２３", "abc-123"),
        ("left\u2014right", "left-right"),
        ("straße", "stra-e"),
        ("a\t\nb", "a-b"),
        ("x", "x"),
    ],
)
def test_slugify(text: str, expected: str) -> None:
    assert slugify(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "---", "!?.", "日本語"])
def test_slugify_rejects_text_without_slug_characters(text: str) -> None:
    with pytest.raises(SlugError, match="no ASCII letters or digits"):
        slugify(text)


@pytest.mark.parametrize("value", [None, 7, b"abc"])
def test_slugify_rejects_non_strings(value: object) -> None:
    with pytest.raises(SlugError, match="must be a string"):
        slugify(value)  # type: ignore[arg-type]


def test_slug_error_is_value_error() -> None:
    assert issubclass(SlugError, ValueError)


def test_collisions_get_numeric_suffixes_in_order() -> None:
    result = allocate_slugs(["Post", "post", "POST!"])
    assert result == ("post", "post-2", "post-3")


def test_suffix_skips_slug_claimed_by_literal_text() -> None:
    result = allocate_slugs(["a 2", "a", "a", "a"])
    assert result == ("a-2", "a", "a-3", "a-4")


def test_literal_text_colliding_with_suffix_is_suffixed() -> None:
    result = allocate_slugs(["a", "a", "a-2"])
    assert result == ("a", "a-2", "a-2-2")


def test_existing_slugs_are_reserved_and_gaps_filled() -> None:
    result = allocate_slugs(["a", "a"], existing=["a", "a-3", "a"])
    assert result == ("a-2", "a-4")


def test_accepts_generators_and_is_deterministic() -> None:
    texts = ["B", "a", "b"]
    first = allocate_slugs(text for text in texts)
    assert first == ("b", "a", "b-2")
    assert allocate_slugs(texts) == first


def test_empty_input() -> None:
    assert allocate_slugs([]) == ()


def test_allocator_keeps_state_between_calls() -> None:
    allocator = SlugAllocator(existing={"docs"})
    assert allocator.allocate("Docs") == "docs-2"
    assert allocator.allocate("Docs") == "docs-3"
    assert allocator.allocate("Guide") == "guide"


def test_failed_allocation_reserves_nothing() -> None:
    allocator = SlugAllocator()
    with pytest.raises(SlugError):
        allocator.allocate("!!!")
    assert allocator.allocate("a") == "a"


@pytest.mark.parametrize(
    "slug", ["", "Upper", "has space", "-a", "a-", "a--b", "é", "a\n", None, 3]
)
def test_rejects_invalid_existing_slugs(slug: object) -> None:
    with pytest.raises(SlugError, match="not a valid slug"):
        SlugAllocator(existing=[slug])  # type: ignore[list-item]


@pytest.mark.parametrize("value", ["abc", b"abc", None, 5])
def test_rejects_non_iterable_or_bare_string_collections(value: object) -> None:
    with pytest.raises(SlugError, match="existing must be an iterable"):
        SlugAllocator(existing=value)  # type: ignore[arg-type]
    with pytest.raises(SlugError, match="texts must be an iterable"):
        allocate_slugs(value)  # type: ignore[arg-type]


def test_allocate_slugs_rejects_invalid_item() -> None:
    with pytest.raises(SlugError, match="must be a string"):
        allocate_slugs(["ok", None])  # type: ignore[list-item]
