"""Pure-stdlib inverted index over a temporal knowledge graph.

A :class:`TemporalFact` is a ``subject -> predicate -> object`` edge that holds
over the half-open interval ``[valid_from, valid_to)`` (``valid_to=None`` means
the fact is still open).  Each fact carries labels and one or more
:class:`Provenance` records naming where it came from, in either a
``"public repo"`` or a ``"private repo"``.

:class:`TemporalGraphIndex` keeps three inverted indexes (keyword tokens,
labels and provenance sources) so that lookups need no embedding models:

- :meth:`TemporalGraphIndex.search` combines keyword, label, time and
  visibility filters (all filters must match);
- :meth:`TemporalGraphIndex.provenance` and
  :meth:`TemporalGraphIndex.facts_from_source` answer provenance lookups.

Keywords are tokenized as lowercase ASCII alphanumeric runs; labels are
normalized to lowercase.  Every result is ordered by ``(valid_from, fact_id)``
so outputs are deterministic regardless of insertion order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES = frozenset({PUBLIC_REPO, PRIVATE_REPO})

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> tuple[str, ...]:
    """Return the unique lowercase alphanumeric tokens of ``text`` in order."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return tuple(dict.fromkeys(_TOKEN_RE.findall(text.lower())))


@dataclass(frozen=True, order=True)
class Provenance:
    """Where a fact was observed: a source, its visibility and a locator."""

    source: str
    visibility: str
    locator: str = ""

    def __post_init__(self) -> None:
        _require_text(self.source, "provenance source")
        if self.visibility not in VISIBILITIES:
            raise ValueError(
                f"provenance visibility must be {PUBLIC_REPO!r} or {PRIVATE_REPO!r}"
            )
        if not isinstance(self.locator, str):
            raise TypeError("provenance locator must be a string")


@dataclass(frozen=True)
class TemporalFact:
    """A labelled graph edge valid over ``[valid_from, valid_to)``."""

    fact_id: str
    subject: str
    predicate: str
    obj: str
    valid_from: int
    valid_to: int | None = None
    labels: frozenset[str] = frozenset()
    provenance: tuple[Provenance, ...] = ()
    text: str = ""

    def __post_init__(self) -> None:
        _require_text(self.fact_id, "fact_id")
        _require_text(self.subject, "subject")
        _require_text(self.predicate, "predicate")
        _require_text(self.obj, "obj")
        _require_time(self.valid_from, "valid_from")
        if self.valid_to is not None:
            _require_time(self.valid_to, "valid_to")
            if self.valid_to <= self.valid_from:
                raise ValueError("valid_to must be greater than valid_from")
        if isinstance(self.labels, str) or not isinstance(self.labels, Iterable):
            raise TypeError("labels must be an iterable of strings")
        labels = frozenset(_normalize_label(label) for label in self.labels)
        object.__setattr__(self, "labels", labels)
        provenance = tuple(self.provenance)
        if not provenance:
            raise ValueError("a fact needs at least one provenance record")
        for record in provenance:
            if not isinstance(record, Provenance):
                raise TypeError("provenance entries must be Provenance records")
        object.__setattr__(self, "provenance", tuple(sorted(set(provenance))))
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")

    def is_valid_at(self, instant: int) -> bool:
        """Return whether the fact holds at ``instant``."""
        _require_time(instant, "instant")
        if instant < self.valid_from:
            return False
        return self.valid_to is None or instant < self.valid_to

    def tokens(self) -> tuple[str, ...]:
        """Return the keyword tokens indexed for this fact."""
        return tokenize(" ".join((self.subject, self.predicate, self.obj, self.text)))


class TemporalGraphIndex:
    """Keyword, label and provenance inverted indexes over temporal facts."""

    def __init__(self, facts: Iterable[TemporalFact] = ()) -> None:
        self._facts: dict[str, TemporalFact] = {}
        self._by_token: dict[str, set[str]] = {}
        self._by_label: dict[str, set[str]] = {}
        self._by_source: dict[str, set[str]] = {}
        for fact in facts:
            self.add(fact)

    def __len__(self) -> int:
        return len(self._facts)

    def __contains__(self, fact_id: object) -> bool:
        return fact_id in self._facts

    def add(self, fact: TemporalFact) -> None:
        """Index ``fact``; raises ``ValueError`` if its id is already present."""
        if not isinstance(fact, TemporalFact):
            raise TypeError("only TemporalFact instances can be indexed")
        if fact.fact_id in self._facts:
            raise ValueError(f"duplicate fact_id: {fact.fact_id!r}")
        self._facts[fact.fact_id] = fact
        for token in fact.tokens():
            self._by_token.setdefault(token, set()).add(fact.fact_id)
        for label in fact.labels:
            self._by_label.setdefault(label, set()).add(fact.fact_id)
        for record in fact.provenance:
            self._by_source.setdefault(record.source, set()).add(fact.fact_id)

    def get(self, fact_id: str) -> TemporalFact:
        """Return the fact stored under ``fact_id``; raises ``KeyError`` if absent."""
        try:
            return self._facts[fact_id]
        except KeyError:
            raise KeyError(f"unknown fact_id: {fact_id!r}") from None

    def search(
        self,
        query: str = "",
        *,
        labels: Iterable[str] = (),
        at: int | None = None,
        visibility: str | None = None,
    ) -> tuple[TemporalFact, ...]:
        """Return facts matching every given filter.

        ``query`` tokens must all appear in a fact (an empty query matches
        everything), every label in ``labels`` must be present, ``at`` keeps
        facts valid at that instant, and ``visibility`` keeps facts with at
        least one provenance record of that visibility.
        """
        if isinstance(labels, str):
            raise TypeError("labels must be an iterable of strings, not a string")
        if at is not None:
            _require_time(at, "at")
        if visibility is not None and visibility not in VISIBILITIES:
            raise ValueError(
                f"visibility must be {PUBLIC_REPO!r} or {PRIVATE_REPO!r}"
            )
        candidates = set(self._facts)
        for token in tokenize(query):
            candidates &= self._by_token.get(token, set())
        for label in labels:
            candidates &= self._by_label.get(_normalize_label(label), set())
        facts = (self._facts[fact_id] for fact_id in candidates)
        return _ordered(
            fact
            for fact in facts
            if (at is None or fact.is_valid_at(at))
            and (
                visibility is None
                or any(r.visibility == visibility for r in fact.provenance)
            )
        )

    def provenance(self, fact_id: str) -> tuple[Provenance, ...]:
        """Return the sorted provenance records of ``fact_id``."""
        return self.get(fact_id).provenance

    def facts_from_source(self, source: str) -> tuple[TemporalFact, ...]:
        """Return every fact with a provenance record from ``source``."""
        _require_text(source, "source")
        return _ordered(self._facts[i] for i in self._by_source.get(source, ()))

    def history(self, subject: str, predicate: str) -> tuple[TemporalFact, ...]:
        """Return the timeline of facts for a ``subject``/``predicate`` pair."""
        _require_text(subject, "subject")
        _require_text(predicate, "predicate")
        return _ordered(
            fact
            for fact in self._facts.values()
            if fact.subject == subject and fact.predicate == predicate
        )

    def labels(self) -> tuple[str, ...]:
        """Return every indexed label, sorted."""
        return tuple(sorted(self._by_label))

    def sources(self) -> tuple[str, ...]:
        """Return every indexed provenance source, sorted."""
        return tuple(sorted(self._by_source))


def _ordered(facts: Iterable[TemporalFact]) -> tuple[TemporalFact, ...]:
    return tuple(sorted(facts, key=lambda fact: (fact.valid_from, fact.fact_id)))


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


def _require_time(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer timestamp")


def _normalize_label(label: object) -> str:
    return _require_text(label, "label").strip().lower()
