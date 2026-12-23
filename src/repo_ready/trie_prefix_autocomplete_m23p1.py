"""Deterministic prefix trie with sorted prefix completions.

Pure standard library.  :class:`PrefixTrie` stores text words character by
character and supports:

- :meth:`PrefixTrie.insert` / :meth:`PrefixTrie.delete`: add or remove one
  word; both return whether the stored set changed.  Deleting prunes trie
  nodes that no longer lead to any word.
- :meth:`PrefixTrie.contains`: exact-word lookup (a prefix alone does not
  count as a stored word).
- :meth:`PrefixTrie.complete`: every stored word starting with a prefix, in
  lexicographic order (by code point, which equals UTF-8 byte order), with an
  optional limit.

Words must be non-empty ``str`` values that encode as UTF-8; prefixes may be
empty (which matches every word).  Invalid input raises :class:`TypeError`
for wrong types and :class:`ValueError` for empty, non-UTF-8 or out-of-range
values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = ["PrefixTrie"]


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    terminal: bool = False


def _validate_text(value: object, name: str, *, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not allow_empty and not value:
        raise ValueError(f"{name} must be non-empty")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} is not valid UTF-8 text") from None
    return value


def _validate_limit(limit: object) -> int | None:
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError(f"limit must be an int or None, got {type(limit).__name__}")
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

    def __contains__(self, word: object) -> bool:
        return self.contains(word)  # type: ignore[arg-type]

    def insert(self, word: str) -> bool:
        """Store ``word``; return ``True`` if it was not already present."""
        word = _validate_text(word, "word", allow_empty=False)
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if node.terminal:
            return False
        node.terminal = True
        self._size += 1
        return True

    def delete(self, word: str) -> bool:
        """Remove ``word``; return ``True`` if it was present."""
        word = _validate_text(word, "word", allow_empty=False)
        path = [self._root]
        for ch in word:
            nxt = path[-1].children.get(ch)
            if nxt is None:
                return False
            path.append(nxt)
        node = path[-1]
        if not node.terminal:
            return False
        node.terminal = False
        self._size -= 1
        # Prune nodes left without a word or a descendant word.
        for i in range(len(word), 0, -1):
            child = path[i]
            if child.terminal or child.children:
                break
            del path[i - 1].children[word[i - 1]]
        return True

    def contains(self, word: str) -> bool:
        """Return ``True`` if ``word`` itself is stored (exact match)."""
        word = _validate_text(word, "word", allow_empty=False)
        node = self._find(word)
        return node is not None and node.terminal

    def complete(self, prefix: str = "", limit: int | None = None) -> list[str]:
        """Return stored words starting with ``prefix``, sorted ascending.

        At most ``limit`` words are returned when ``limit`` is given; ``0``
        returns an empty list.  An empty ``prefix`` matches every word.
        """
        prefix = _validate_text(prefix, "prefix", allow_empty=True)
        max_results = _validate_limit(limit)
        if max_results == 0:
            return []
        start = self._find(prefix)
        if start is None:
            return []
        results: list[str] = []
        # Depth-first walk: a word is emitted before its extensions, and
        # children are visited in ascending character order.
        stack: list[tuple[str, _Node]] = [(prefix, start)]
        while stack:
            text, node = stack.pop()
            if node.terminal:
                results.append(text)
                if max_results is not None and len(results) >= max_results:
                    break
            for ch in sorted(node.children, reverse=True):
                stack.append((text + ch, node.children[ch]))
        return results

    def _find(self, text: str) -> _Node | None:
        node = self._root
        for ch in text:
            node = node.children.get(ch)  # type: ignore[assignment]
            if node is None:
                return None
        return node
