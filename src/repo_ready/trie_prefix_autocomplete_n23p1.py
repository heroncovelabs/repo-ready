"""Deterministic prefix trie with autocomplete for ASCII/UTF-8 text.

:class:`PrefixTrie` stores a set of words and supports insert, delete, exact
lookup and prefix completion.  Completions are sorted by Unicode code point,
which is the same order as sorting their UTF-8 bytes, so the result never
depends on insertion order.

Words are matched exactly: there is no case folding, whitespace stripping or
Unicode normalization.  The empty string is an ordinary word, and the empty
prefix matches every stored word.

Every method that takes text raises ``TypeError`` for a non-``str`` argument
and ``ValueError`` for a string that cannot be encoded as UTF-8 (one holding a
lone surrogate).  Only the standard library is used.
"""

from __future__ import annotations

__all__ = ["PrefixTrie"]


class _Node:
    __slots__ = ("children", "is_word")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.is_word = False


class PrefixTrie:
    """A set of words indexed by prefix."""

    def __init__(self) -> None:
        self._root = _Node()
        self._size = 0

    def __len__(self) -> int:
        """Return the number of stored words."""
        return self._size

    def __contains__(self, word: object) -> bool:
        """Support ``word in trie``; same rules as :meth:`contains`."""
        return self.contains(word)  # type: ignore[arg-type]

    def insert(self, word: str) -> bool:
        """Store ``word``; return ``True`` if it was not already stored."""
        _validate_text(word, "word")
        node = self._root
        for char in word:
            child = node.children.get(char)
            if child is None:
                child = node.children[char] = _Node()
            node = child
        if node.is_word:
            return False
        node.is_word = True
        self._size += 1
        return True

    def delete(self, word: str) -> bool:
        """Remove ``word``; return ``True`` if it was stored.

        Branches that no longer lead to a stored word are pruned.
        """
        _validate_text(word, "word")
        node = self._root
        path: list[tuple[_Node, str]] = []
        for char in word:
            child = node.children.get(char)
            if child is None:
                return False
            path.append((node, char))
            node = child
        if not node.is_word:
            return False
        node.is_word = False
        self._size -= 1
        for parent, char in reversed(path):
            child = parent.children[char]
            if child.is_word or child.children:
                break
            del parent.children[char]
        return True

    def contains(self, word: str) -> bool:
        """Return ``True`` only if exactly ``word`` is stored."""
        _validate_text(word, "word")
        node = self._find(word)
        return node is not None and node.is_word

    def complete(self, prefix: str) -> list[str]:
        """Return every stored word starting with ``prefix``, sorted.

        The result includes ``prefix`` itself when it is a stored word, and is
        empty when nothing matches.
        """
        _validate_text(prefix, "prefix")
        start = self._find(prefix)
        if start is None:
            return []
        words: list[str] = []
        # An explicit stack keeps long words clear of the recursion limit.
        stack: list[tuple[_Node, str]] = [(start, prefix)]
        while stack:
            node, text = stack.pop()
            if node.is_word:
                words.append(text)
            # Pushed in reverse so that the smallest character is popped first.
            for char in sorted(node.children, reverse=True):
                stack.append((node.children[char], text + char))
        return words

    def _find(self, text: str) -> _Node | None:
        node = self._root
        for char in text:
            child = node.children.get(char)
            if child is None:
                return None
            node = child
        return node


def _validate_text(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be encodable as UTF-8") from exc
