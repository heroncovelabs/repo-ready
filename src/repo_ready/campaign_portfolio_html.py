"""Self-contained HTML executive dashboard for a modernization campaign.

``render_campaign_portfolio_html`` turns a campaign portfolio mapping into a
single static HTML page aimed at executives: headline KPI tiles (backlog
items, submitted work, accepted PRs, merged-without-repair rate, exceptions
and spend), a per-workstream table and an exceptions list.

The portfolio mapping is intentionally forgiving::

    {
        "campaign": "Q3 modernization",
        "currency": "USD",
        "budget": 250000,
        "workstreams": [
            {
                "name": "payments",
                "owner": "team-payments",
                "backlog_items": 40,
                "submitted": 30,
                "accepted": 24,
                "merged_without_repair": 20,
                "exceptions": 2,
                "spend": 120000,
            },
            ...
        ],
        "exceptions": [
            {"id": "EX-1", "workstream": "payments", "summary": "...",
             "severity": "high", "status": "open"},
            ...
        ],
    }

Missing or invalid numbers count as ``0``; negative numbers are clamped to
``0``.  The merged-without-repair rate is ``merged_without_repair / accepted``
(``0.0`` when nothing was accepted) and is clamped to 0-100%.  Spend is
compared against an optional ``budget`` to show remaining budget and a
percentage of budget consumed.

Every piece of portfolio text is passed through :func:`html.escape`; the page
uses only inline CSS and no JavaScript, so it loads no external resources.
Output is deterministic for a given input.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SEVERITIES = ("critical", "high", "medium", "low")
DEFAULT_SEVERITY = "medium"
EXCEPTION_STATUSES = ("open", "mitigated", "closed")
DEFAULT_STATUS = "open"

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:72rem;margin:0 auto;padding:1.5rem}
h1{margin:0 0 .25rem;font-size:1.6rem;word-break:break-word}
h2{font-size:1.2rem;margin:2rem 0 .75rem}
.summary{margin:0 0 1rem;color:#555}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:1rem}
.tile{background:#fff;border-radius:.5rem;padding:1rem 1.25rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
.tile .label{display:block;font-size:.8rem;text-transform:uppercase;\
letter-spacing:.04em;color:#616161}
.tile .value{display:block;font-size:1.8rem;font-weight:700;\
font-variant-numeric:tabular-nums}
.tile .note{display:block;font-size:.8rem;color:#757575}
table{width:100%;border-collapse:collapse;background:#fff;border-radius:.5rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
th,td{padding:.5rem .75rem;border-bottom:1px solid #eee;text-align:right;\
font-variant-numeric:tabular-nums}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left;\
word-break:break-word}
tfoot td{font-weight:600}
.good{color:#2e7d32}
.warn{color:#ef6c00}
.bad{color:#c62828}
.muted{color:#757575}
ul.exceptions{list-style:none;margin:0;padding:0}
ul.exceptions li{background:#fff;border-radius:.5rem;padding:.75rem 1rem;\
margin-bottom:.5rem;box-shadow:0 1px 3px rgba(0,0,0,.12)}
.sev{display:inline-block;min-width:4.5rem;margin-right:.5rem;padding:0 .35rem;\
border-radius:.25rem;color:#fff;font-size:.75rem;text-align:center}
.sev-critical{background:#b71c1c}
.sev-high{background:#c62828}
.sev-medium{background:#ef6c00}
.sev-low{background:#616161}
"""


@dataclass(frozen=True)
class WorkstreamRow:
    """Normalized dashboard row for one campaign workstream."""

    name: str
    owner: str
    backlog_items: int
    submitted: int
    accepted: int
    merged_without_repair: int
    exceptions: int
    spend: float

    @property
    def merged_rate(self) -> float:
        """Percentage of accepted PRs merged without repair (0-100)."""
        if self.accepted <= 0:
            return 0.0
        return min(100.0, 100.0 * self.merged_without_repair / self.accepted)


@dataclass(frozen=True)
class ExceptionRow:
    """Normalized campaign exception entry."""

    id: str
    workstream: str
    summary: str
    severity: str
    status: str


@dataclass(frozen=True)
class PortfolioSummary:
    """Aggregate campaign metrics across all workstreams."""

    workstreams: tuple[WorkstreamRow, ...]
    exceptions: tuple[ExceptionRow, ...]
    backlog_items: int
    submitted: int
    accepted: int
    merged_without_repair: int
    exception_count: int
    open_exceptions: int
    spend: float
    budget: float | None

    @property
    def merged_rate(self) -> float:
        """Percentage of accepted PRs merged without repair (0-100)."""
        if self.accepted <= 0:
            return 0.0
        return min(100.0, 100.0 * self.merged_without_repair / self.accepted)

    @property
    def remaining_budget(self) -> float | None:
        """Budget minus spend (``None`` when no budget was supplied)."""
        if self.budget is None:
            return None
        return self.budget - self.spend

    @property
    def budget_used_pct(self) -> float | None:
        """Percentage of budget consumed (``None`` when no budget was supplied)."""
        if self.budget is None or self.budget <= 0:
            return None
        return 100.0 * self.spend / self.budget


def summarize_portfolio(portfolio: Mapping[str, Any]) -> PortfolioSummary:
    """Normalize ``portfolio`` into a :class:`PortfolioSummary`.

    Non-mapping workstream/exception entries are skipped, invalid numbers
    become ``0`` and negative numbers are clamped to ``0``.  Workstreams are
    sorted by name (ties keep input order) so output is deterministic.

    Raises ``TypeError`` if ``portfolio`` is not a mapping.
    """
    if not isinstance(portfolio, Mapping):
        raise TypeError("portfolio must be a mapping")

    rows = [_workstream(item) for item in _mappings(portfolio.get("workstreams"))]
    rows.sort(key=lambda row: row.name)
    exceptions = [_exception(item) for item in _mappings(portfolio.get("exceptions"))]
    exceptions.sort(key=lambda row: (row.id, row.workstream, row.summary))

    return PortfolioSummary(
        workstreams=tuple(rows),
        exceptions=tuple(exceptions),
        backlog_items=sum(row.backlog_items for row in rows),
        submitted=sum(row.submitted for row in rows),
        accepted=sum(row.accepted for row in rows),
        merged_without_repair=sum(row.merged_without_repair for row in rows),
        exception_count=sum(row.exceptions for row in rows),
        open_exceptions=sum(1 for row in exceptions if row.status == "open"),
        spend=sum(row.spend for row in rows),
        budget=_optional_amount(portfolio.get("budget")),
    )


def render_campaign_portfolio_html(
    portfolio: Mapping[str, Any],
    *,
    title: str = "Modernization campaign portfolio",
) -> str:
    """Render ``portfolio`` as a self-contained HTML executive dashboard.

    See :func:`summarize_portfolio` for input handling.  Raises ``TypeError``
    if ``portfolio`` is not a mapping or ``title`` is not a string.
    """
    if not isinstance(portfolio, Mapping):
        raise TypeError("portfolio must be a mapping")
    if not isinstance(title, str):
        raise TypeError("title must be a string")

    summary = summarize_portfolio(portfolio)
    campaign = _text(portfolio.get("campaign"))
    heading = _esc(title.strip() or "Modernization campaign portfolio")
    currency = _text(portfolio.get("currency")) or "USD"
    count = len(summary.workstreams)

    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{heading}</title>",
        f"<style>\n{_CSS}</style>",
        "</head>",
        "<body>",
        "<main>",
        f"<h1>{heading}</h1>",
        f'<p class="summary">{_esc(campaign) if campaign else "Campaign portfolio"}'
        f" - {count} {'workstream' if count == 1 else 'workstreams'}</p>",
        '<section class="tiles">',
        *_tiles(summary, currency),
        "</section>",
        "<h2>Workstreams</h2>",
        *_workstream_table(summary, currency),
        "<h2>Exceptions</h2>",
        *_exception_list(summary),
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def _tiles(summary: PortfolioSummary, currency: str) -> list[str]:
    tiles = [
        _tile("Backlog items", str(summary.backlog_items), "planned work"),
        _tile("Submitted work", str(summary.submitted), "PRs submitted"),
        _tile("Accepted PRs", str(summary.accepted), "reviewed and accepted"),
        _tile(
            "Merged without repair",
            f"{summary.merged_rate:.1f}%",
            f"{summary.merged_without_repair} of {summary.accepted} accepted",
            _rate_class(summary.merged_rate),
        ),
        _tile(
            "Exceptions",
            str(summary.exception_count),
            f"{summary.open_exceptions} open",
            "bad" if summary.open_exceptions else "good",
        ),
        _tile("Spend", _money(summary.spend, currency), _budget_note(summary, currency)),
    ]
    return tiles


def _tile(label: str, value: str, note: str, css_class: str = "") -> str:
    value_class = f' class="value {css_class}"' if css_class else ' class="value"'
    return (
        '<div class="tile">'
        f'<span class="label">{_esc(label)}</span>'
        f"<span{value_class}>{_esc(value)}</span>"
        f'<span class="note">{_esc(note)}</span>'
        "</div>"
    )


def _budget_note(summary: PortfolioSummary, currency: str) -> str:
    remaining = summary.remaining_budget
    used = summary.budget_used_pct
    if remaining is None:
        return "no budget set"
    note = f"{_money(remaining, currency)} remaining"
    if used is not None:
        note += f" ({used:.1f}% of budget used)"
    return note


def _workstream_table(summary: PortfolioSummary, currency: str) -> list[str]:
    if not summary.workstreams:
        return ['<p class="muted">No workstreams reported.</p>']
    lines = [
        "<table>",
        "<thead>",
        "<tr>"
        '<th scope="col">Workstream</th>'
        '<th scope="col">Owner</th>'
        '<th scope="col">Backlog</th>'
        '<th scope="col">Submitted</th>'
        '<th scope="col">Accepted</th>'
        '<th scope="col">Merged w/o repair</th>'
        '<th scope="col">Exceptions</th>'
        '<th scope="col">Spend</th>'
        "</tr>",
        "</thead>",
        "<tbody>",
    ]
    for row in summary.workstreams:
        lines.append(
            "<tr>"
            f"<td>{_esc(row.name)}</td>"
            f"<td>{_esc(row.owner) if row.owner else '<span class=\"muted\">-</span>'}</td>"
            f"<td>{row.backlog_items}</td>"
            f"<td>{row.submitted}</td>"
            f"<td>{row.accepted}</td>"
            f'<td class="{_rate_class(row.merged_rate)}">{row.merged_rate:.1f}%</td>'
            f"<td>{row.exceptions}</td>"
            f"<td>{_esc(_money(row.spend, currency))}</td>"
            "</tr>"
        )
    lines += [
        "</tbody>",
        "<tfoot>",
        "<tr>"
        "<td>Total</td><td></td>"
        f"<td>{summary.backlog_items}</td>"
        f"<td>{summary.submitted}</td>"
        f"<td>{summary.accepted}</td>"
        f'<td class="{_rate_class(summary.merged_rate)}">{summary.merged_rate:.1f}%</td>'
        f"<td>{summary.exception_count}</td>"
        f"<td>{_esc(_money(summary.spend, currency))}</td>"
        "</tr>",
        "</tfoot>",
        "</table>",
    ]
    return lines


def _exception_list(summary: PortfolioSummary) -> list[str]:
    if not summary.exceptions:
        return ['<p class="muted">No exceptions recorded.</p>']
    lines = ['<ul class="exceptions">']
    for row in summary.exceptions:
        label = row.severity.upper()
        detail = f"{row.workstream} - {row.status}" if row.workstream else row.status
        lines.append(
            "<li>"
            f'<span class="sev sev-{_esc(row.severity)}">{_esc(label)}</span>'
            f"<strong>{_esc(row.id)}</strong> {_esc(row.summary)}"
            f' <span class="muted">({_esc(detail)})</span>'
            "</li>"
        )
    lines.append("</ul>")
    return lines


def _workstream(item: Mapping[str, Any]) -> WorkstreamRow:
    return WorkstreamRow(
        name=_text(item.get("name")) or "unnamed workstream",
        owner=_text(item.get("owner")),
        backlog_items=_count(item.get("backlog_items")),
        submitted=_count(item.get("submitted")),
        accepted=_count(item.get("accepted")),
        merged_without_repair=_count(item.get("merged_without_repair")),
        exceptions=_count(item.get("exceptions")),
        spend=_amount(item.get("spend")),
    )


def _exception(item: Mapping[str, Any]) -> ExceptionRow:
    severity = _text(item.get("severity")).lower()
    if severity not in SEVERITIES:
        severity = DEFAULT_SEVERITY
    status = _text(item.get("status")).lower()
    if status not in EXCEPTION_STATUSES:
        status = DEFAULT_STATUS
    return ExceptionRow(
        id=_text(item.get("id")) or "unlabelled exception",
        workstream=_text(item.get("workstream")),
        summary=_text(item.get("summary")),
        severity=severity,
        status=status,
    )


def _rate_class(rate: float) -> str:
    if rate >= 90.0:
        return "good"
    if rate >= 70.0:
        return "warn"
    return "bad"


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _mappings(items: object) -> list[Mapping[str, Any]]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        return []
    return [item for item in items if isinstance(item, Mapping)]


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _amount(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, float(value))


def _optional_amount(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, float(value))


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
