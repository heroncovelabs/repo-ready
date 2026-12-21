"""Self-contained HTML modernization risk matrix across repositories.

``render_upgrade_risk_matrix_html`` turns a collection of :class:`RepoRiskRow`
into a single static HTML page with one table row per repository and one column
per dimension: runtime end-of-life risk, test determinism score, breaking-API
count and estimated Verified Swarm wave count.

Rows are ordered most urgent first: by EOL risk, then lowest determinism score,
then most breaking APIs, then most waves, then repository name.

Cells are banded as follows (the value is always printed, so colour is never
the only signal):

============== ======= ============= =====
dimension      good    warn          bad
============== ======= ============= =====
determinism    >= 95   >= 80         < 80
breaking APIs  0       1-10          > 10
waves          0-1     2-3           > 3
============== ======= ============= =====

Every piece of caller text is passed through :func:`html.escape`; the page uses
only inline CSS and no JavaScript, so it loads no external resources.  Output is
deterministic for a given input.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from dataclasses import dataclass

EOL_RISKS = ("critical", "high", "medium", "low", "unknown")
DEFAULT_TITLE = "Modernization Risk Matrix"

_EOL_CLASSES = {
    "critical": "bad",
    "high": "bad",
    "medium": "warn",
    "low": "good",
    "unknown": "muted",
}
# ``unknown`` ranks above ``low``: an unassessed runtime is not a safe one.
_EOL_ORDER = {"critical": 0, "high": 1, "medium": 2, "unknown": 3, "low": 4}

_CSS = """\
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;\
color:#212121;background:#f5f5f5;line-height:1.5}
main{max-width:72rem;margin:0 auto;padding:1.5rem}
h1{margin:0 0 .25rem;font-size:1.6rem;word-break:break-word}
.summary{margin:0 0 1rem;color:#555}
table{width:100%;border-collapse:collapse;background:#fff;\
box-shadow:0 1px 3px rgba(0,0,0,.12)}
th,td{padding:.5rem .75rem;border:1px solid #eee;text-align:right;\
font-variant-numeric:tabular-nums}
th:first-child{text-align:left;word-break:break-word}
.good{background:#e8f5e9;color:#1b5e20}
.warn{background:#fff3e0;color:#a84300}
.bad{background:#ffebee;color:#b71c1c}
.muted{color:#616161}
"""


@dataclass(frozen=True)
class RepoRiskRow:
    """Modernization risk inputs for one repository.

    ``eol_risk`` is one of :data:`EOL_RISKS`.  ``determinism_score`` is a
    percentage from 0 to 100 (higher is better), or ``None`` when it has not
    been measured.  ``breaking_api_count`` and ``wave_count`` (estimated
    Verified Swarm waves) are non-negative integers.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for values
    outside those ranges.
    """

    repo: str
    eol_risk: str
    determinism_score: float | None
    breaking_api_count: int
    wave_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.repo, str):
            raise TypeError("repo must be a string")
        if not self.repo.strip():
            raise ValueError("repo must not be blank")
        if not isinstance(self.eol_risk, str):
            raise TypeError("eol_risk must be a string")
        if self.eol_risk not in EOL_RISKS:
            raise ValueError(f"eol_risk must be one of {EOL_RISKS}")
        score = self.determinism_score
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise TypeError("determinism_score must be a number or None")
            # The chained comparison is also false for NaN.
            if not 0 <= score <= 100:
                raise ValueError("determinism_score must be between 0 and 100")
        for name in ("breaking_api_count", "wave_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must not be negative")


def render_upgrade_risk_matrix_html(
    rows: Iterable[RepoRiskRow],
    *,
    title: str = DEFAULT_TITLE,
) -> str:
    """Render ``rows`` as a self-contained HTML risk matrix.

    A blank ``title`` falls back to the default.  Raises ``TypeError`` if
    ``title`` is not a string or any row is not a :class:`RepoRiskRow`.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    items = list(rows)
    if not all(isinstance(row, RepoRiskRow) for row in items):
        raise TypeError("rows must contain only RepoRiskRow instances")
    items.sort(key=_urgency)

    heading = _esc(title.strip() or DEFAULT_TITLE)
    count = len(items)
    waves = sum(row.wave_count for row in items)
    breaking = sum(row.breaking_api_count for row in items)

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
        f'<p class="summary">{count} {"repository" if count == 1 else "repositories"}'
        f" - {breaking} breaking {'API' if breaking == 1 else 'APIs'}"
        f" - {waves} estimated Verified Swarm {'wave' if waves == 1 else 'waves'}</p>",
        *_table(items),
        "</main>",
        "</body>",
        "</html>",
    ]
    return "\n".join(parts) + "\n"


def _table(rows: list[RepoRiskRow]) -> list[str]:
    if not rows:
        return ['<p class="muted">No repositories assessed.</p>']
    return [
        "<table>",
        "<thead>",
        "<tr>"
        '<th scope="col">Repository</th>'
        '<th scope="col">Runtime EOL risk</th>'
        '<th scope="col">Test determinism</th>'
        '<th scope="col">Breaking APIs</th>'
        '<th scope="col">Verified Swarm waves</th>'
        "</tr>",
        "</thead>",
        "<tbody>",
        *(_table_row(row) for row in rows),
        "</tbody>",
        "</table>",
    ]


def _table_row(row: RepoRiskRow) -> str:
    score = row.determinism_score
    if score is None:
        score_cell = _cell("not measured", "muted")
    else:
        score_class = "good" if score >= 95 else "warn" if score >= 80 else "bad"
        # Truncate so a score never displays as reaching a band it is below.
        score_cell = _cell(f"{int(score * 10) / 10:.1f}%", score_class)
    breaking = row.breaking_api_count
    breaking_class = "good" if breaking == 0 else "warn" if breaking <= 10 else "bad"
    waves = row.wave_count
    waves_class = "good" if waves <= 1 else "warn" if waves <= 3 else "bad"
    return (
        "<tr>"
        f'<th scope="row">{_esc(row.repo)}</th>'
        f"{_cell(row.eol_risk, _EOL_CLASSES[row.eol_risk])}"
        f"{score_cell}"
        f"{_cell(str(breaking), breaking_class)}"
        f"{_cell(str(waves), waves_class)}"
        "</tr>"
    )


def _cell(text: str, css_class: str) -> str:
    return f'<td class="{_esc(css_class)}">{_esc(text)}</td>'


def _urgency(row: RepoRiskRow) -> tuple[int, float, int, int, str]:
    # Unmeasured determinism sorts ahead of every measured score.
    score = -1.0 if row.determinism_score is None else float(row.determinism_score)
    return (
        _EOL_ORDER[row.eol_risk],
        score,
        -row.breaking_api_count,
        -row.wave_count,
        row.repo,
    )


def _esc(text: str) -> str:
    return html.escape(text, quote=True)
