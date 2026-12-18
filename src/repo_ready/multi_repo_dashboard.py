"""Self-contained HTML readiness dashboard across many repositories.

``render_multi_repo_dashboard`` turns a sequence of per-repository reports
(each a mapping with a ``name`` and status ``counts`` as produced by
:func:`repo_ready.scorecard.compute_repo_scorecard`, plus an optional
``score``) into a single static HTML page: an org-wide summary and one table
row per repository with pass/warn/fail counts.

Rows are pre-sorted server-side by ``sort_by`` and ties are broken by name, so
output is deterministic for a given input.  Column headers are also clickable
for in-browser re-sorting via a small inline script that never touches report
text.  Every piece of report text is passed through :func:`html.escape`; the
page loads no external resources.
"""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SORT_KEYS = ("name", "pass", "warn", "fail", "total", "score")
STATUSES = ("pass", "warn", "fail")
COLUMN_LABELS = {
    "name": "Repository",
    "pass": "Pass",
    "warn": "Warn",
    "fail": "Fail",
    "total": "Total",
    "score": "Score",
}

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:64rem;margin:0 auto;padding:1.5rem}
h1{margin:0 0 .25rem;font-size:1.6rem;word-break:break-word}
.summary{margin:0 0 1rem;color:#555}
table{width:100%;border-collapse:collapse;background:#fff;border-radius:.5rem;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
th,td{padding:.5rem .75rem;border-bottom:1px solid #eee;text-align:right;\
font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left;word-break:break-word}
th button{font:inherit;font-weight:600;background:none;border:0;padding:0;cursor:pointer}
tfoot td{font-weight:600}
.pass{color:#2e7d32}
.warn{color:#ef6c00}
.fail{color:#c62828}
.muted{color:#757575}
"""

_SCRIPT = """\
(function(){
var table=document.getElementById("repos");
table.querySelectorAll("th[data-col]").forEach(function(th){
th.querySelector("button").addEventListener("click",function(){
var col=Number(th.getAttribute("data-col"));
var asc=th.getAttribute("aria-sort")!=="ascending";
table.querySelectorAll("th[data-col]").forEach(function(o){o.removeAttribute("aria-sort");});
th.setAttribute("aria-sort",asc?"ascending":"descending");
var body=table.tBodies[0];
var rows=Array.prototype.slice.call(body.rows);
rows.sort(function(a,b){
var x=a.cells[col].getAttribute("data-value"),y=b.cells[col].getAttribute("data-value");
var r=col===0?x.localeCompare(y):Number(x)-Number(y);
return asc?r:-r;
});
rows.forEach(function(row){body.appendChild(row);});
});
});
})();
"""


@dataclass(frozen=True)
class RepoRow:
    """Normalized dashboard row for one repository."""

    name: str
    passed: int
    warned: int
    failed: int
    score: float | None

    @property
    def total(self) -> int:
        return self.passed + self.warned + self.failed


def summarize_repos(
    repos: Sequence[Mapping[str, Any]], *, sort_by: str = "fail", descending: bool = True
) -> list[RepoRow]:
    """Normalize ``repos`` into rows sorted by ``sort_by`` (ties broken by name).

    Non-mapping entries are skipped; missing or invalid counts become ``0`` and
    an invalid ``score`` becomes ``None`` (sorted below every real score).

    Raises ``TypeError`` if ``repos`` is not a sequence and ``ValueError`` if
    ``sort_by`` is not one of :data:`SORT_KEYS`.
    """
    if isinstance(repos, (str, bytes)) or not isinstance(repos, Sequence):
        raise TypeError("repos must be a sequence of mappings")
    if sort_by not in SORT_KEYS:
        raise ValueError(f"sort_by must be one of {', '.join(SORT_KEYS)}")

    rows = [_row(repo) for repo in repos if isinstance(repo, Mapping)]
    rows.sort(key=lambda row: row.name)
    # Stable second pass: ties keep ascending name order even when reversed.
    rows.sort(key=lambda row: _sort_value(row, sort_by), reverse=descending)
    return rows


def render_multi_repo_dashboard(
    repos: Sequence[Mapping[str, Any]],
    *,
    title: str = "Org readiness dashboard",
    sort_by: str = "fail",
    descending: bool = True,
) -> str:
    """Render ``repos`` as a self-contained HTML org readiness dashboard.

    See :func:`summarize_repos` for input handling and sorting.  Raises
    ``TypeError`` if ``title`` is not a string.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = summarize_repos(repos, sort_by=sort_by, descending=descending)
    heading = _esc(title.strip() or "Org readiness dashboard")
    totals = {status: sum(_count(row, status) for row in rows) for status in STATUSES}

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
        f'<p class="summary">{len(rows)} {"repository" if len(rows) == 1 else "repositories"}'
        f" - {totals['pass']} pass, {totals['warn']} warn, {totals['fail']} fail</p>",
    ]
    if rows:
        parts += [
            '<table id="repos">',
            "<thead>",
            _header_row(sort_by, descending),
            "</thead>",
            "<tbody>",
            *(_body_row(row) for row in rows),
            "</tbody>",
            "<tfoot>",
            "<tr><td>Total</td>"
            + "".join(f'<td class="{status}">{totals[status]}</td>' for status in STATUSES)
            + f"<td>{sum(totals.values())}</td><td></td></tr>",
            "</tfoot>",
            "</table>",
            f"<script>\n{_SCRIPT}</script>",
        ]
    else:
        parts.append('<p class="muted">No repositories reported.</p>')
    parts += ["</main>", "</body>", "</html>"]
    return "\n".join(parts) + "\n"


def _header_row(sort_by: str, descending: bool) -> str:
    cells = []
    for col, key in enumerate(SORT_KEYS):
        aria = ""
        if key == sort_by:
            aria = f' aria-sort="{"descending" if descending else "ascending"}"'
        cells.append(
            f'<th scope="col" data-col="{col}"{aria}>'
            f'<button type="button">{COLUMN_LABELS[key]}</button></th>'
        )
    return "<tr>" + "".join(cells) + "</tr>"


def _body_row(row: RepoRow) -> str:
    name = _esc(row.name)
    score_value = "-1" if row.score is None else f"{row.score:.1f}"
    score_text = "-" if row.score is None else f"{row.score:.1f}"
    return (
        f'<tr><td data-value="{name}">{name}</td>'
        + "".join(
            f'<td class="{status}" data-value="{_count(row, status)}">{_count(row, status)}</td>'
            for status in STATUSES
        )
        + f'<td data-value="{row.total}">{row.total}</td>'
        f'<td data-value="{score_value}">{score_text}</td></tr>'
    )


def _row(repo: Mapping[str, Any]) -> RepoRow:
    counts = repo.get("counts")
    if not isinstance(counts, Mapping):
        counts = {}
    name = repo.get("name")
    return RepoRow(
        name=(name.strip() if isinstance(name, str) else "") or "unnamed repository",
        passed=_non_negative_int(counts.get("pass")),
        warned=_non_negative_int(counts.get("warn")),
        failed=_non_negative_int(counts.get("fail")),
        score=_score(repo.get("score")),
    )


def _count(row: RepoRow, status: str) -> int:
    return {"pass": row.passed, "warn": row.warned, "fail": row.failed}[status]


def _sort_value(row: RepoRow, key: str) -> str | float:
    if key == "name":
        return row.name
    if key == "total":
        return row.total
    if key == "score":
        return -1.0 if row.score is None else row.score
    return _count(row, key)


def _non_negative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _score(value: object) -> float | None:
    """Coerce ``value`` to a finite score clamped to 0-100 (``None`` if invalid)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return min(100.0, max(0.0, float(value)))


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
