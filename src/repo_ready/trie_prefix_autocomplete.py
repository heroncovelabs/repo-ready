"""Deterministic prefix trie for ASCII/UTF-8 autocompletion.

``PrefixTrie`` stores a set of non-empty words and supports insertion,
deletion, exact lookup and prefix completion.  Completions are returned in
lexicographic order by Unicode code point, which matches the byte order of the
UTF-8 encoding, so identical contents always yield identical output regardless
of insertion order.  Words and prefixes must be ``str`` values that encode to
UTF-8 (lone surrogates are rejected).
"""

from __future__ import annotations

from collections.abc import Iterable


class _Node:
    __slots__ = ("children", "terminal")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.terminal = False


class PrefixTrie:
    """A set of words indexed by prefix."""

    def __init__(self, words: Iterable[str] = ()) -> None:
        self._root = _Node()
        self._size = 0
        for word in words:
            self.insert(word)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and _is_utf8(word) and self._find(word) is not None

    def insert(self, word: str) -> bool:
        """Add ``word``; return ``True`` if it was not already present."""
        _validate_word(word)
        node = self._root
        for char in word:
            node = node.children.setdefault(char, _Node())
        if node.terminal:
            return False
        node.terminal = True
        self._size += 1
        return True

    def delete(self, word: str) -> bool:
        """Remove ``word``; return ``True`` if it was present.

        Branches left without any word are pruned so the trie stays minimal.
        """
        _validate_word(word)
        path: list[tuple[_Node, str]] = []
        node = self._root
        for char in word:
            child = node.children.get(char)
            if child is None:
                return False
            path.append((node, char))
            node = child
        if not node.terminal:
            return False
        node.terminal = False
        self._size -= 1
        for parent, char in reversed(path):
            child = parent.children[char]
            if child.terminal or child.children:
                break
            del parent.children[char]
        return True

    def contains(self, word: str) -> bool:
        """Return ``True`` if ``word`` was inserted exactly (not just as a prefix)."""
        _validate_word(word)
        return self._find(word) is not None

    def complete(self, prefix: str, limit: int | None = None) -> list[str]:
        """Return stored words starting with ``prefix`` in sorted order.

        An empty prefix matches every word.  ``limit`` caps the number of
        results; ``None`` means no cap.
        """
        _validate_text(prefix, "prefix")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer or None")
        node = self._root
        for char in prefix:
            node = node.children.get(char)
            if node is None:
                return []
        results: list[str] = []
        # Depth-first walk with children pushed in reverse order, so words pop
        # off the stack in ascending code-point order without recursion.
        stack: list[tuple[str, _Node]] = [(prefix, node)]
        while stack and (limit is None or len(results) < limit):
            text, current = stack.pop()
            if current.terminal:
                results.append(text)
            for char in sorted(current.children, reverse=True):
                stack.append((text + char, current.children[char]))
        return results

    def _find(self, word: str) -> _Node | None:
        node = self._root
        for char in word:
            node = node.children.get(char)
            if node is None:
                return None
        return node if node.terminal else None


def _validate_word(word: str) -> None:
    _validate_text(word, "word")
    if not word:
        raise ValueError("word must be a non-empty string")


def _validate_text(text: str, name: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a str, got {type(text).__name__}")
    if not _is_utf8(text):
        raise ValueError(f"{name} must be encodable as UTF-8")


def _is_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True
