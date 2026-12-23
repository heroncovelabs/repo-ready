"""Deterministic prefix trie with sorted prefix completions.

Pure standard library.  :class:`PrefixTrie` stores non-empty UTF-8 text
words (any Unicode code points that encode as UTF-8, so ASCII is a subset).

- :meth:`PrefixTrie.insert` adds a word and reports whether it was new.
- :meth:`PrefixTrie.delete` removes a word, pruning unused nodes, and reports
  whether it was present.  A word that is only a prefix of stored words is
  not present.
- :meth:`PrefixTrie.contains` is an exact-match lookup.
- :meth:`PrefixTrie.complete` returns the stored words starting with a prefix
  in lexicographic order, optionally capped by ``limit``.

Lexicographic order is code point order, which equals UTF-8 byte order.  A
word sorts before every longer word it is a prefix of.  Output never depends
on insertion order.

Invalid input raises :class:`ValueError`: non-string or empty words, text that
is not encodable as UTF-8 (such as lone surrogates), and a ``limit`` that is
not ``None`` or a non-negative ``int`` (``bool`` is rejected).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = ["PrefixTrie"]


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    is_word: bool = False


def _validate_text(value: object, name: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}")
    if value == "" and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} is not valid UTF-8 text: {value!r}") from None
    return value


def _validate_limit(limit: object) -> int | None:
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"limit must be an int or None, got {limit!r}")
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    return limit


class PrefixTrie:
    """A set of text words supporting prefix completion in sorted order."""

    def __init__(self, words: Iterable[str] = ()) -> None:
        self._root = _Node()
        self._size = 0
        for word in words:
            self.insert(word)

    def __len__(self) -> int:
        return self._size

    def _find(self, text: str) -> _Node | None:
        node = self._root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node

    def insert(self, word: str) -> bool:
        """Store ``word``; return ``True`` if it was not already present."""
        word = _validate_text(word, "word", allow_empty=False)
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if node.is_word:
            return False
        node.is_word = True
        self._size += 1
        return True

    def contains(self, word: str) -> bool:
        """Return ``True`` only if ``word`` itself was inserted (exact match)."""
        word = _validate_text(word, "word", allow_empty=False)
        node = self._find(word)
        return node is not None and node.is_word

    def delete(self, word: str) -> bool:
        """Remove ``word``; return ``True`` if it was present.

        Nodes that no longer lead to any stored word are pruned.
        """
        word = _validate_text(word, "word", allow_empty=False)
        path = [self._root]
        for ch in word:
            nxt = path[-1].children.get(ch)
            if nxt is None:
                return False
            path.append(nxt)
        end = path[-1]
        if not end.is_word:
            return False
        end.is_word = False
        self._size -= 1
        for depth in range(len(word), 0, -1):
            child = path[depth]
            if child.is_word or child.children:
                break
            del path[depth - 1].children[word[depth - 1]]
        return True

    def complete(self, prefix: str = "", limit: int | None = None) -> list[str]:
        """Return stored words starting with ``prefix`` in sorted order.

        The empty prefix matches every word.  ``limit`` caps the number of
        results; ``None`` means no cap and ``0`` returns an empty list.
        """
        prefix = _validate_text(prefix, "prefix", allow_empty=True)
        cap = _validate_limit(limit)
        start = self._find(prefix)
        if start is None:
            return []
        results: list[str] = []
        stack: list[tuple[_Node, str]] = [(start, prefix)]
        while stack and (cap is None or len(results) < cap):
            node, text = stack.pop()
            if node.is_word:
                results.append(text)
            for ch in sorted(node.children, reverse=True):
                stack.append((node.children[ch], text + ch))
        return results
