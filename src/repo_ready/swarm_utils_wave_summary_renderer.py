"""Render a concise executive markdown summary of a completed swarm wave.

Each :class:`WaveCard` records one Graded unit of work from the wave: its id,
a short title, whether it targeted a public repo or a private repo, its
review status (``accepted``, ``rejected`` or ``pending``) and an optional
one-line note such as a rejection reason.

:func:`render_wave_summary` validates the cards and returns markdown with a
headline count, the acceptance rate of decided cards, a public repo / private
repo breakdown and one section per status.  Cards are ordered by ``card_id``
so the output depends only on the cards, never on input order.  Long sections
are truncated to ``max_items_per_section`` entries.  The summary is signed
"The Ormas team".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

STATUSES: tuple[str, ...] = ("accepted", "rejected", "pending")
VISIBILITIES: tuple[str, ...] = ("public", "private")
SIGNATURE = "The Ormas team"

_CARD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MARKDOWN_SPECIAL_RE = re.compile(r"([\\`*_\[\]<>#|])")


class WaveSummaryError(ValueError):
    """Raised for malformed cards or summary options."""


@dataclass(frozen=True)
class WaveCard:
    """One Graded card of a wave.

    ``title`` and ``note`` have internal whitespace collapsed; ``status`` and
    ``visibility`` are lower-cased.  Invalid values raise
    :class:`WaveSummaryError`.
    """

    card_id: str
    title: str
    status: str
    visibility: str
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.card_id, str) or not _CARD_ID_RE.match(self.card_id):
            raise WaveSummaryError(
                f"card_id must match {_CARD_ID_RE.pattern}, got {self.card_id!r}"
            )
        title = _clean_text(self.card_id, "title", self.title)
        if not title:
            raise WaveSummaryError(f"card {self.card_id!r}: title must not be empty")
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "note", _clean_text(self.card_id, "note", self.note))
        object.__setattr__(
            self, "status", _choice(self.card_id, "status", self.status, STATUSES)
        )
        object.__setattr__(
            self,
            "visibility",
            _choice(self.card_id, "visibility", self.visibility, VISIBILITIES),
        )


def render_wave_summary(
    wave: int,
    cards: Iterable[WaveCard],
    *,
    max_items_per_section: int = 10,
) -> str:
    """Return the executive markdown summary for ``wave``.

    Raises :class:`WaveSummaryError` for a negative or non-integer ``wave``,
    a ``max_items_per_section`` below 1, non-:class:`WaveCard` items,
    duplicate card ids or an empty wave.
    """
    if isinstance(wave, bool) or not isinstance(wave, int) or wave < 0:
        raise WaveSummaryError("wave must be a non-negative integer")
    if (
        isinstance(max_items_per_section, bool)
        or not isinstance(max_items_per_section, int)
        or max_items_per_section < 1
    ):
        raise WaveSummaryError("max_items_per_section must be a positive integer")

    ordered = _validated_cards(cards)
    by_status = {
        status: [card for card in ordered if card.status == status]
        for status in STATUSES
    }
    counts = {status: len(by_status[status]) for status in STATUSES}
    public = sum(1 for card in ordered if card.visibility == "public")

    lines = [
        f"# Wave {wave} summary",
        "",
        f"**{_plural(len(ordered), 'Graded card')}:** {counts['accepted']} accepted, "
        f"{counts['rejected']} rejected, {counts['pending']} pending.",
        "",
        f"- Acceptance rate: {_acceptance_rate(counts['accepted'], counts['rejected'])}",
        f"- Scope: {_plural(public, 'public repo card')}, "
        f"{_plural(len(ordered) - public, 'private repo card')}",
    ]
    for status in STATUSES:
        section = by_status[status]
        lines.extend(["", f"## {status.capitalize()} ({len(section)})", ""])
        if not section:
            lines.append("_None._")
            continue
        lines.extend(_card_line(card) for card in section[:max_items_per_section])
        hidden = len(section) - max_items_per_section
        if hidden > 0:
            lines.append(f"- _...and {hidden} more_")
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)


def _validated_cards(cards: Iterable[WaveCard]) -> tuple[WaveCard, ...]:
    by_id: dict[str, WaveCard] = {}
    for card in cards:
        if not isinstance(card, WaveCard):
            raise WaveSummaryError(f"expected WaveCard, got {type(card).__name__}")
        if card.card_id in by_id:
            raise WaveSummaryError(f"duplicate card id: {card.card_id!r}")
        by_id[card.card_id] = card
    if not by_id:
        raise WaveSummaryError("wave must contain at least one card")
    return tuple(by_id[card_id] for card_id in sorted(by_id))


def _card_line(card: WaveCard) -> str:
    line = f"- `{card.card_id}` {_escape(card.title)} ({card.visibility} repo)"
    if card.note:
        line += f": {_escape(card.note)}"
    return line


def _acceptance_rate(accepted: int, rejected: int) -> str:
    decided = accepted + rejected
    if not decided:
        return "n/a (no decided cards)"
    percent = (accepted * 200 + decided) // (decided * 2)
    return f"{percent}% ({accepted} of {decided} decided)"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _escape(text: str) -> str:
    return _MARKDOWN_SPECIAL_RE.sub(r"\\\1", text)


def _clean_text(card_id: str, name: str, value: object) -> str:
    if not isinstance(value, str):
        raise WaveSummaryError(f"card {card_id!r}: {name} must be a string")
    return " ".join(value.split())


def _choice(card_id: str, name: str, value: object, allowed: tuple[str, ...]) -> str:
    normalized = value.strip().lower() if isinstance(value, str) else ""
    if normalized not in allowed:
        raise WaveSummaryError(
            f"card {card_id!r}: {name} must be one of {', '.join(allowed)}, got {value!r}"
        )
    return normalized
