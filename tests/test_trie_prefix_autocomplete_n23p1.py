"""Tests for the prefix trie autocomplete module."""

from __future__ import annotations

import pytest

from repo_ready.trie_prefix_autocomplete_n23p1 import PrefixTrie


def _trie(*words: str) -> PrefixTrie:
    trie = PrefixTrie()
    for word in words:
        trie.insert(word)
    return trie


def test_empty_trie() -> None:
    trie = PrefixTrie()
    assert len(trie) == 0
    assert trie.complete("") == []
    assert trie.complete("a") == []
    assert not trie.contains("")
    assert not trie.contains("a")
    assert trie.delete("a") is False
    assert trie.delete("") is False


def test_insert_and_exact_lookup() -> None:
    trie = PrefixTrie()
    assert trie.insert("car") is True
    assert trie.contains("car")
    assert "car" in trie
    assert not trie.contains("ca")
    assert not trie.contains("cart")
    assert "dog" not in trie
    assert len(trie) == 1


def test_duplicate_insert_is_ignored() -> None:
    trie = _trie("car")
    assert trie.insert("car") is False
    assert len(trie) == 1
    assert trie.complete("") == ["car"]


def test_completions_are_sorted_and_include_prefix_word() -> None:
    trie = _trie("cart", "dog", "car", "carbon", "cat")
    assert trie.complete("car") == ["car", "carbon", "cart"]
    assert trie.complete("ca") == ["car", "carbon", "cart", "cat"]
    assert trie.complete("") == ["car", "carbon", "cart", "cat", "dog"]
    assert trie.complete("cab") == []
    assert trie.complete("carts") == []


def test_completions_do_not_depend_on_insertion_order() -> None:
    words = ["b", "ab", "a", "B", "a b", "1"]
    expected = ["1", "B", "a", "a b", "ab", "b"]
    assert _trie(*words).complete("") == expected
    assert _trie(*reversed(words)).complete("") == expected


def test_utf8_words_sort_by_code_point() -> None:
    words = ["\U0001f600", "\u00e9clair", "zebra", "\u65e5\u672c", "\uffff"]
    result = _trie(*words).complete("")
    assert result == ["zebra", "\u00e9clair", "\u65e5\u672c", "\uffff", "\U0001f600"]
    assert result == sorted(words, key=lambda word: word.encode("utf-8"))
    assert _trie(*words).complete("\u65e5") == ["\u65e5\u672c"]


def test_no_case_folding_stripping_or_normalization() -> None:
    trie = _trie("Car", "\u00e9")
    assert not trie.contains("car")
    assert not trie.contains("Car ")
    assert not trie.contains("e\u0301")
    assert trie.complete("c") == []


def test_empty_string_is_a_word() -> None:
    trie = _trie("a")
    assert trie.insert("") is True
    assert trie.contains("")
    assert len(trie) == 2
    assert trie.complete("") == ["", "a"]
    assert trie.delete("") is True
    assert trie.complete("") == ["a"]


def test_delete_prefix_word_keeps_longer_words() -> None:
    trie = _trie("car", "cart")
    assert trie.delete("car") is True
    assert not trie.contains("car")
    assert trie.complete("car") == ["cart"]
    assert len(trie) == 1


def test_delete_longer_word_keeps_prefix_word() -> None:
    trie = _trie("car", "carbon")
    assert trie.delete("carbon") is True
    assert trie.complete("") == ["car"]
    assert trie.complete("carb") == []


def test_delete_keeps_sibling_branch() -> None:
    trie = _trie("cab", "cat")
    assert trie.delete("cab") is True
    assert trie.complete("ca") == ["cat"]


@pytest.mark.parametrize("missing", ["ca", "carts", "dog", ""])
def test_delete_missing_word_changes_nothing(missing: str) -> None:
    trie = _trie("car", "cart")
    assert trie.delete(missing) is False
    assert trie.complete("") == ["car", "cart"]
    assert len(trie) == 2


def test_delete_twice_then_reinsert() -> None:
    trie = _trie("car")
    assert trie.delete("car") is True
    assert trie.delete("car") is False
    assert len(trie) == 0
    assert trie.complete("") == []
    assert trie.insert("car") is True
    assert trie.complete("c") == ["car"]


def test_very_long_word_does_not_recurse() -> None:
    word = "a" * 5000
    trie = _trie(word)
    assert trie.complete("") == [word]
    assert trie.delete(word) is True
    assert trie.complete("a") == []


@pytest.mark.parametrize("method", ["insert", "delete", "contains", "complete"])
@pytest.mark.parametrize("value", [None, 1, b"car", ["c"]])
def test_non_string_input_raises_type_error(method: str, value: object) -> None:
    trie = _trie("car")
    with pytest.raises(TypeError, match="must be a str"):
        getattr(trie, method)(value)
    assert trie.complete("") == ["car"]


@pytest.mark.parametrize("method", ["insert", "delete", "contains", "complete"])
def test_lone_surrogate_raises_value_error(method: str) -> None:
    trie = _trie("car")
    with pytest.raises(ValueError, match="UTF-8"):
        getattr(trie, method)("ca\ud800")
    assert trie.complete("") == ["car"]


def test_membership_operator_rejects_non_string() -> None:
    with pytest.raises(TypeError, match="must be a str"):
        _ = 1 in PrefixTrie()
