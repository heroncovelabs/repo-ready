"""Canonical, collision-free slugs for ontology entity identifiers.

Subsystem, repository (public repo or private repo) and capability names reach
Graded reports in many spellings.  :func:`normalize_slug` folds one spelling
into a canonical lowercase ``[a-z0-9]`` slug with single ``-`` separators, and
:func:`assign_slugs` maps a batch of distinct identifiers onto slugs that never
collide: when two different identifiers fold to the same slug, each one gets a
stable hash suffix derived from its exact original text, so the result does not
depend on input order.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

ENTITY_KINDS: tuple[str, ...] = ("subsystem", "repository", "capability")
MAX_SLUG_LENGTH = 64
HASH_LENGTH = 8

_SEPARATORS = re.compile(r"[^a-z0-9]+")


class SlugError(ValueError):
    """Raised when an identifier cannot be turned into a slug."""


@dataclass(frozen=True)
class EntitySlug:
    """An original identifier, its entity kind and its canonical slug."""

    kind: str
    original: str
    slug: str


def _check_kind(kind: str) -> None:
    if kind not in ENTITY_KINDS:
        raise SlugError(f"unknown entity kind: {kind!r}")


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise SlugError("identifier must be a string")
    return text


def normalize_slug(text: str, *, max_length: int = MAX_SLUG_LENGTH) -> str:
    """Return the canonical slug of ``text``.

    Unicode is NFKD-folded and accents are dropped, case is lowered, and every
    run of other characters becomes one ``-``.  Raises :class:`SlugError` for
    non-strings, an invalid ``max_length`` or text with no usable characters.
    """
    text = _check_text(text)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise SlugError("max_length must be a positive integer")
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    slug = _SEPARATORS.sub("-", folded.lower()).strip("-")
    if not slug:
        raise SlugError(f"identifier has no slug characters: {text!r}")
    return slug[:max_length].rstrip("-")


def _digest(kind: str, original: str) -> str:
    data = f"{kind}\0{original}".encode("utf-8", "surrogatepass")
    return hashlib.sha256(data).hexdigest()[:HASH_LENGTH]


def _with_suffix(base: str, suffix: str, max_length: int) -> str:
    room = max(max_length - len(suffix) - 1, 1)
    head = base[:room].rstrip("-") or base[:room]
    return f"{head}-{suffix}"


def assign_slugs(
    identifiers: Iterable[str],
    *,
    kind: str = "subsystem",
    max_length: int = MAX_SLUG_LENGTH,
) -> dict[str, str]:
    """Map each distinct identifier to a unique canonical slug.

    Identifiers that fold to the same slug are all disambiguated with a hash of
    ``kind`` and their exact text, so every result is independent of input
    order.  A rare clash of the disambiguated slugs is resolved with a numeric
    counter in sorted-identifier order.  The returned dict is ordered by
    identifier.
    """
    _check_kind(kind)
    unique = sorted({_check_text(i) for i in identifiers})
    groups: dict[str, list[str]] = {}
    for original in unique:
        groups.setdefault(normalize_slug(original, max_length=max_length), []).append(original)
    result: dict[str, str] = {}
    taken: set[str] = set()
    for base, members in groups.items():
        if len(members) == 1:
            result[members[0]] = base
            taken.add(base)
    for base, members in groups.items():
        if len(members) == 1:
            continue
        for original in members:
            digest = _digest(kind, original)
            candidate = _with_suffix(base, digest, max_length)
            counter = 2
            while candidate in taken:
                candidate = _with_suffix(base, f"{digest}-{counter}", max_length)
                counter += 1
            taken.add(candidate)
            result[original] = candidate
    return dict(sorted(result.items()))


def build_entity_slugs(entities: Iterable[tuple[str, str]]) -> list[EntitySlug]:
    """Slug ``(kind, identifier)`` pairs; slugs are unique across all kinds."""
    pairs = sorted({(k, _check_text(i)) for k, i in entities})
    for kind, _ in pairs:
        _check_kind(kind)
    bases = {p: normalize_slug(p[1]) for p in pairs}
    counts: dict[str, int] = {}
    for base in bases.values():
        counts[base] = counts.get(base, 0) + 1
    taken = {b for b, n in counts.items() if n == 1}
    out: list[EntitySlug] = []
    for pair in pairs:
        base = bases[pair]
        slug = base
        if counts[base] > 1:
            digest = _digest(*pair)
            slug = _with_suffix(base, digest, MAX_SLUG_LENGTH)
            counter = 2
            while slug in taken:
                slug = _with_suffix(base, f"{digest}-{counter}", MAX_SLUG_LENGTH)
                counter += 1
            taken.add(slug)
        out.append(EntitySlug(pair[0], pair[1], slug))
    return out
