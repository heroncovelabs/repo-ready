import pytest

from repo_ready.porter_suffix_trimmer_lite_n23p1 import (
    trim_inflectional_suffix,
    trimInflectionalSuffix,
)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("caresses", "caress"),
        ("ponies", "poni"),
        ("ties", "ti"),
        ("caress", "caress"),
        ("cats", "cat"),
        ("Cats", "cat"),
        ("ss", "ss"),
        ("s", ""),
    ],
)
def test_plural_rules(word: str, expected: str) -> None:
    assert trimInflectionalSuffix(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("feed", "feed"),
        ("agreed", "agree"),
        ("plastered", "plaster"),
        ("motoring", "motor"),
        ("sing", "sing"),
        ("bled", "bled"),
        ("dying", "dy"),
    ],
)
def test_ed_and_ing_rules(word: str, expected: str) -> None:
    assert trimInflectionalSuffix(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("conflated", "conflate"),
        ("troubled", "trouble"),
        ("sized", "size"),
        ("hopping", "hop"),
        ("falling", "fall"),
        ("hoping", "hope"),
        ("filing", "file"),
    ],
)
def test_repair_rules_after_removal(word: str, expected: str) -> None:
    assert trimInflectionalSuffix(word) == expected


def test_snake_case_alias_is_same_function() -> None:
    assert trim_inflectional_suffix is trimInflectionalSuffix
    assert trim_inflectional_suffix("cats") == "cat"


def test_deterministic_across_calls() -> None:
    first = [trimInflectionalSuffix(w) for w in ("ponies", "hopping", "agreed")]
    second = [trimInflectionalSuffix(w) for w in ("ponies", "hopping", "agreed")]
    assert first == second == ["poni", "hop", "agree"]


@pytest.mark.parametrize("bad", [None, 3, b"cats", ["cats"]])
def test_non_string_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        trimInflectionalSuffix(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", " cats", "cats ", "two words", "cats1", "a-b", "café"])
def test_invalid_words_raise_value_error(bad: str) -> None:
    with pytest.raises(ValueError):
        trimInflectionalSuffix(bad)
