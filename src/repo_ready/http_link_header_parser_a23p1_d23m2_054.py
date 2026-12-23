"""Parse RFC 8288 HTTP ``Link`` pagination headers (next, prev, last)."""

from __future__ import annotations

from dataclasses import dataclass

PAGINATION_RELS: tuple[str, ...] = ("next", "prev", "last")
_TCHARS = frozenset("!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


class LinkHeaderError(ValueError):
    """Raised when a Link header is malformed or not a string."""


@dataclass(frozen=True)
class LinkRelation:
    """One pagination relation: its relation type, target and other params."""

    rel: str
    url: str
    params: tuple[tuple[str, str], ...] = ()


def _split_outside(text: str, sep: str) -> list[str]:
    """Split on ``sep`` outside of ``<...>`` and double quotes."""
    parts: list[str] = []
    buf: list[str] = []
    in_angle = False
    in_quote = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(text):
                i += 1
                buf.append(text[i])
            elif ch == '"':
                in_quote = False
        elif in_angle:
            buf.append(ch)
            if ch == ">":
                in_angle = False
        elif ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == "<":
            in_angle = True
            buf.append(ch)
        elif ch == sep:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if in_quote:
        raise LinkHeaderError("unterminated quoted string")
    if in_angle:
        raise LinkHeaderError("unterminated '<' in link target")
    parts.append("".join(buf))
    return parts


def _unquote(value: str) -> str:
    if len(value) < 2 or value[-1] != '"':
        raise LinkHeaderError(f"malformed quoted string: {value!r}")
    out: list[str] = []
    inner = value[1:-1]
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "\\":
            i += 1
            if i >= len(inner):
                raise LinkHeaderError(f"dangling escape in {value!r}")
            ch = inner[i]
        elif ch == '"':
            raise LinkHeaderError(f"unescaped quote in {value!r}")
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_param(raw: str) -> tuple[str, str]:
    name, eq, value = raw.partition("=")
    name = name.strip().lower()
    if not name or not set(name) <= _TCHARS:
        raise LinkHeaderError(f"invalid parameter name: {raw!r}")
    if not eq:
        return name, ""
    value = value.strip()
    if not value:
        raise LinkHeaderError(f"empty value for parameter {name!r}")
    if value.startswith('"'):
        return name, _unquote(value)
    if not set(value) <= _TCHARS:
        raise LinkHeaderError(f"invalid token value for {name!r}: {value!r}")
    return name, value


def parse_link_header(header: str) -> tuple[LinkRelation, ...]:
    """Parse a Link header into next/prev/last relation records.

    Links whose rel values contain none of next/prev/last are dropped. A link
    with several space separated rels yields one record per pagination rel,
    in header order. Anything malformed raises ``LinkHeaderError``.
    """
    if not isinstance(header, str):
        raise LinkHeaderError("Link header must be a string")
    if not header.strip():
        raise LinkHeaderError("Link header is empty")
    records: list[LinkRelation] = []
    for element in _split_outside(header, ","):
        element = element.strip()
        if not element:
            raise LinkHeaderError("empty link element")
        if not element.startswith("<"):
            raise LinkHeaderError(f"link must start with '<': {element!r}")
        end = element.index(">")
        url = element[1:end].strip()
        if not url:
            raise LinkHeaderError("empty link target")
        rest = element[end + 1 :].strip()
        if rest and not rest.startswith(";"):
            raise LinkHeaderError(f"unexpected text after target: {rest!r}")
        params: list[tuple[str, str]] = []
        if rest:
            for raw in _split_outside(rest[1:], ";"):
                raw = raw.strip()
                if not raw:
                    raise LinkHeaderError("empty link parameter")
                params.append(_parse_param(raw))
        rel_values = [v for k, v in params if k == "rel"]
        if not rel_values:
            raise LinkHeaderError(f"missing rel parameter for {url!r}")
        rels = rel_values[0].lower().split()
        if not rels:
            raise LinkHeaderError(f"empty rel parameter for {url!r}")
        other = tuple((k, v) for k, v in params if k != "rel")
        seen: set[str] = set()
        for rel in rels:
            if rel in PAGINATION_RELS and rel not in seen:
                seen.add(rel)
                records.append(LinkRelation(rel=rel, url=url, params=other))
    return tuple(records)


def get_relation(
    relations: tuple[LinkRelation, ...], rel: str
) -> LinkRelation | None:
    """Return the first relation with the given rel, or None."""
    for item in relations:
        if item.rel == rel:
            return item
    return None
