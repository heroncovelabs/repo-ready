"""Deterministic prefix trie with insert, delete, lookup and sorted completions."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional


def _validate(text: object, name: str, allow_empty: bool) -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a str, got {type(text).__name__}")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} is not valid UTF-8 text") from exc
    if not allow_empty and text == "":
        raise ValueError(f"{name} must not be empty")
    return text


class _Node:
    __slots__ = ("children", "terminal")

    def __init__(self) -> None:
        self.children: Dict[str, _Node] = {}
        self.terminal = False


class Trie:
    """Prefix trie; completions are sorted by code point (== UTF-8 byte order)."""

    def __init__(self, words: Optional[Iterable[str]] = None) -> None:
        self._root = _Node()
        self._size = 0
        if words is not None:
            if isinstance(words, str):
                raise TypeError("words must be an iterable of str, not str")
            for word in words:
                self.insert(word)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and self.contains(word)

    def insert(self, word: str) -> bool:
        """Insert word; return True if newly added, False if already present."""
        _validate(word, "word", allow_empty=False)
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if node.terminal:
            return False
        node.terminal = True
        self._size += 1
        return True

    def contains(self, word: str) -> bool:
        """Exact lookup."""
        _validate(word, "word", allow_empty=False)
        node = self._find(word)
        return node is not None and node.terminal

    def delete(self, word: str) -> bool:
        """Remove word; return True if it was present. Prunes dead branches."""
        _validate(word, "word", allow_empty=False)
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

    def completions(self, prefix: str = "", limit: Optional[int] = None) -> List[str]:
        """Return stored words starting with prefix, sorted; optional limit."""
        _validate(prefix, "prefix", allow_empty=True)
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise TypeError("limit must be an int or None")
            if limit < 0:
                raise ValueError("limit must be non-negative")
        node = self._find(prefix)
        out: List[str] = []
        if node is None or limit == 0:
            return out
        stack = [(node, prefix)]
        while stack:
            cur, text = stack.pop()
            if cur.terminal:
                out.append(text)
                if limit is not None and len(out) >= limit:
                    break
            for ch in sorted(cur.children, reverse=True):
                stack.append((cur.children[ch], text + ch))
        return out

    def _find(self, text: str) -> Optional[_Node]:
        node = self._root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node
