"""Deterministic prefix trie with sorted autocomplete (ASCII/UTF-8 text)."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional


class _Node:
    __slots__ = ("children", "terminal")

    def __init__(self) -> None:
        self.children: Dict[str, "_Node"] = {}
        self.terminal: bool = False


def _validate(value: object, name: str, allow_empty: bool) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    if not value and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} is not valid UTF-8 text") from exc
    return value


class Trie:
    """Prefix trie; completions are sorted by Unicode code point order
    (identical to UTF-8 byte order)."""

    def __init__(self) -> None:
        self._root = _Node()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, word: object) -> bool:
        return self.contains(word)  # type: ignore[arg-type]

    def insert(self, word: str) -> bool:
        """Insert word; return True if it was newly added."""
        _validate(word, "word", False)
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if node.terminal:
            return False
        node.terminal = True
        self._size += 1
        return True

    def contains(self, word: str) -> bool:
        """Exact lookup of a stored word."""
        _validate(word, "word", False)
        node = self._find(word)
        return node is not None and node.terminal

    def delete(self, word: str) -> bool:
        """Remove word; return True if it was present. Prunes empty branches."""
        _validate(word, "word", False)
        path = [self._root]
        for ch in word:
            nxt = path[-1].children.get(ch)
            if nxt is None:
                return False
            path.append(nxt)
        if not path[-1].terminal:
            return False
        path[-1].terminal = False
        self._size -= 1
        for i in range(len(word), 0, -1):
            node = path[i]
            if node.terminal or node.children:
                break
            del path[i - 1].children[word[i - 1]]
        return True

    def complete(self, prefix: str = "", limit: Optional[int] = None) -> List[str]:
        """Return stored words starting with prefix, sorted; optional limit."""
        _validate(prefix, "prefix", True)
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise TypeError("limit must be int or None")
            if limit < 0:
                raise ValueError("limit must be non-negative")
        result: List[str] = []
        node = self._find(prefix)
        if node is None or limit == 0:
            return result
        for word in self._walk(node, prefix):
            result.append(word)
            if limit is not None and len(result) >= limit:
                break
        return result

    def _find(self, text: str) -> Optional[_Node]:
        node = self._root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node

    @staticmethod
    def _walk(node: _Node, prefix: str) -> Iterator[str]:
        stack = [(node, prefix)]
        while stack:
            cur, text = stack.pop()
            if cur.terminal:
                yield text
            for ch in sorted(cur.children, reverse=True):
                stack.append((cur.children[ch], text + ch))
