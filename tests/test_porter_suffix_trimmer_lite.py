import pytest

from repo_ready.porter_suffix_trimmer_lite import measure, trim_suffix, trim_suffixes


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("", 0),
        ("tr", 0),
        ("ee", 0),
        ("tree", 0),
        ("y", 0),
        ("by", 0),
        ("trouble", 1),
        ("oats", 1),
        ("trees", 1),
        ("ivy", 1),
        ("troubles", 2),
        ("private", 2),
        ("oaten", 2),
        ("orrery", 2),
        ("TROUBLE", 1),
    ],
)
def test_measure_matches_porter_examples(stem: str, expected: int) -> None:
    assert measure(stem) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("caresses", "caress"),
        ("ponies", "poni"),
        ("ties", "ti"),
        ("caress", "caress"),
        ("cats", "cat"),
    ],
)
def test_step_1a_plurals(word: str, expected: str) -> None:
    assert trim_suffix(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("feed", "feed"),
        ("agreed", "agree"),
        ("plastered", "plaster"),
        ("bled", "bled"),
        ("motoring", "motor"),
        ("sing", "sing"),
    ],
)
def test_step_1b_inflections(word: str, expected: str) -> None:
    assert trim_suffix(word) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("conflated", "conflate"),
        ("troubled", "trouble"),
        ("sized", "size"),
        ("hopping", "hop"),
        ("tanned", "tan"),
        ("falling", "fall"),
        ("hissing", "hiss"),
        ("fizzed", "fizz"),
        ("failing", "fail"),
        ("filing", "file"),
        ("snowing", "snow"),
        ("boxed", "box"),
    ],
)
def test_step_1b_stem_repairs(word: str, expected: str) -> None:
    assert trim_suffix(word) == expected


def test_plural_and_inflection_rules_chain() -> None:
    assert trim_suffix("hoppings") == "hop"
    assert trim_suffix("meetings") == "meet"


@pytest.mark.parametrize("word", ["a", "is", "as", "us", "ed"])
def test_short_words_are_unchanged(word: str) -> None:
    assert trim_suffix(word) == word


@pytest.mark.parametrize("word", ["eed", "red", "ring", "tree", "run"])
def test_words_without_applicable_rule_are_unchanged(word: str) -> None:
    assert trim_suffix(word) == word


def test_y_after_consonant_counts_as_vowel() -> None:
    assert trim_suffix("crying") == "cry"
    assert trim_suffix("syed") == "sy"


def test_input_is_lower_cased() -> None:
    assert trim_suffix("Caresses") == "caress"
    assert trim_suffix("HOPPING") == "hop"
    assert trim_suffix("Is") == "is"


def test_output_is_deterministic_and_idempotent_on_stems() -> None:
    first = trim_suffix("conflated")
    assert first == trim_suffix("conflated")
    assert trim_suffix(first) == first
    assert trim_suffix("cat") == "cat"


def test_trim_suffixes_preserves_order() -> None:
    words = ["cats", "hopping", "agreed", "a", "Ponies"]
    assert trim_suffixes(words) == ["cat", "hop", "agree", "a", "poni"]


def test_trim_suffixes_accepts_any_iterable() -> None:
    assert trim_suffixes(word for word in ("tanned", "fizzed")) == ["tan", "fizz"]
    assert trim_suffixes([]) == []


@pytest.mark.parametrize("bad", [None, 3, b"cats", ["cats"]])
def test_trim_suffix_rejects_non_strings(bad: object) -> None:
    with pytest.raises(TypeError, match="must be a str"):
        trim_suffix(bad)  # type: ignore[arg-type]


def test_trim_suffix_rejects_empty_string() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        trim_suffix("")


@pytest.mark.parametrize("bad", ["cat s", "don't", "cats1", "café", "-ing", " cats"])
def test_trim_suffix_rejects_non_letters(bad: str) -> None:
    with pytest.raises(ValueError, match="only ASCII letters"):
        trim_suffix(bad)


def test_measure_rejects_invalid_input() -> None:
    with pytest.raises(TypeError):
        measure(5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        measure("tr3e")


def test_trim_suffixes_rejects_bare_string() -> None:
    with pytest.raises(TypeError, match="not a single str"):
        trim_suffixes("cats")


def test_trim_suffixes_rejects_invalid_item() -> None:
    with pytest.raises(TypeError):
        trim_suffixes(["cats", 7])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        trim_suffixes(["cats", ""])
