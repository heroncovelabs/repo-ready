"""Basic vCard 3.0/4.0 parser for FN, ORG, TEL and EMAIL properties.

Lines are unfolded according to RFC 6350 section 3.2: a physical line that
starts with a space or horizontal tab continues the previous logical line, and
the line break plus that single leading whitespace character are removed.

Parsing rules:

* Input must be a ``str``; anything else raises ``TypeError``.
* Each card must be delimited by ``BEGIN:VCARD`` and ``END:VCARD``
  (case-insensitive names). Nested, unterminated, or unmatched delimiters raise
  ``ValueError``. Empty input yields an empty list.
* A ``VERSION`` property, when present, must be ``3.0`` or ``4.0``.
* ``FN``, ``TEL`` and ``EMAIL`` values are unescaped (``\\n``, ``\\,``, ``\\;``,
  ``\\\\``) and stripped; an empty value raises ``ValueError``.
* ``ORG`` values are structured: components separated by unescaped ``;`` are
  unescaped, stripped, empty components are dropped, and the remaining
  components are joined with ``", "``. An ORG with no non-empty component
  raises ``ValueError``.
* Property group prefixes (``item1.TEL``) and parameters (``TYPE=work``) are
  ignored. Colons inside double-quoted parameter values do not end the name.
* Properties other than the four above are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ContactCard", "parse_vcards", "unfold_lines", "unescape_value"]

_SUPPORTED_VERSIONS = frozenset({"3.0", "4.0"})


@dataclass(frozen=True)
class ContactCard:
    """Basic fields extracted from one vCard. Each tuple keeps document order."""

    fn: tuple[str, ...] = ()
    org: tuple[str, ...] = ()
    tel: tuple[str, ...] = ()
    email: tuple[str, ...] = ()
    version: str | None = None


def unfold_lines(text: str) -> list[str]:
    """Return logical vCard lines with RFC 6350 line unfolding applied.

    Accepts CRLF or LF line endings. Blank physical lines are dropped.
    Raises ``TypeError`` for non-str input and ``ValueError`` when a
    continuation line appears before any property line.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    logical: list[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        if raw[:1] in (" ", "\t"):
            if not logical:
                raise ValueError("folded continuation line without a preceding property")
            logical[-1] += raw[1:]
        elif raw == "":
            continue
        else:
            logical.append(raw)
    return logical


def unescape_value(value: str) -> str:
    """Undo vCard text escaping: ``\\n``/``\\N`` newline, ``\\,``, ``\\;``, ``\\\\``."""
    out: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            nxt = value[i + 1]
            out.append("\n" if nxt in "nN" else nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_property(line: str) -> tuple[str, str]:
    """Split ``name;params:value`` at the first colon outside double quotes."""
    in_quotes = False
    for index, ch in enumerate(line):
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == ":" and not in_quotes:
            return line[:index], line[index + 1 :]
    raise ValueError(f"property line has no ':' separator: {line!r}")


def _property_name(head: str) -> str:
    """Return the upper-case property name, without group prefix or parameters."""
    name = head.split(";", 1)[0]
    if "." in name:
        name = name.rsplit(".", 1)[1]
    name = name.strip().upper()
    if not name:
        raise ValueError(f"property line has an empty name: {head!r}")
    return name


def _split_components(value: str) -> list[str]:
    """Split on ';' that is not escaped, keeping escape sequences intact."""
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(value):
        ch = value[i]
        if ch == "\\" and i + 1 < len(value):
            buf.append(value[i : i + 2])
            i += 2
            continue
        if ch == ";":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _plain_value(name: str, raw: str) -> str:
    value = unescape_value(raw).strip()
    if not value:
        raise ValueError(f"{name} property has an empty value")
    return value


def _org_value(raw: str) -> str:
    components = [unescape_value(part).strip() for part in _split_components(raw)]
    kept = [component for component in components if component]
    if not kept:
        raise ValueError("ORG property has no non-empty component")
    return ", ".join(kept)


def _parse_version(raw: str) -> str:
    version = raw.strip()
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported vCard VERSION: {version!r}")
    return version


def _build_card(
    fn: list[str],
    org: list[str],
    tel: list[str],
    email: list[str],
    version: str | None,
) -> ContactCard:
    return ContactCard(
        fn=tuple(fn),
        org=tuple(org),
        tel=tuple(tel),
        email=tuple(email),
        version=version,
    )


def parse_vcards(text: str) -> list[ContactCard]:
    """Parse every vCard in ``text`` and return one ``ContactCard`` per card.

    Raises ``TypeError`` for non-str input and ``ValueError`` for malformed
    content (see the module docstring for the full list of rules).
    """
    cards: list[ContactCard] = []
    in_card = False
    fn: list[str] = []
    org: list[str] = []
    tel: list[str] = []
    email: list[str] = []
    version: str | None = None

    for line in unfold_lines(text):
        head, raw_value = _split_property(line)
        name = _property_name(head)

        if name == "BEGIN":
            if in_card:
                raise ValueError("nested BEGIN:VCARD")
            if raw_value.strip().upper() != "VCARD":
                raise ValueError(f"unsupported BEGIN value: {raw_value!r}")
            in_card = True
            fn, org, tel, email, version = [], [], [], [], None
            continue

        if name == "END":
            if not in_card:
                raise ValueError("END:VCARD without matching BEGIN:VCARD")
            if raw_value.strip().upper() != "VCARD":
                raise ValueError(f"unsupported END value: {raw_value!r}")
            cards.append(_build_card(fn, org, tel, email, version))
            in_card = False
            continue

        if not in_card:
            raise ValueError(f"property {name} found outside BEGIN:VCARD/END:VCARD")

        if name == "VERSION":
            version = _parse_version(raw_value)
        elif name == "FN":
            fn.append(_plain_value(name, raw_value))
        elif name == "TEL":
            tel.append(_plain_value(name, raw_value))
        elif name == "EMAIL":
            email.append(_plain_value(name, raw_value))
        elif name == "ORG":
            org.append(_org_value(raw_value))

    if in_card:
        raise ValueError("unterminated vCard: missing END:VCARD")
    return cards
