"""Compute the ROI of a modernization campaign against baseline manual effort.

Inputs
------
:class:`CampaignMetrics` describes one campaign: how many outcomes were
attempted and accepted, how many accepted outcomes merged without repair,
the total settled spend, and the engineering effort model (baseline manual
hours per outcome, review hours per accepted outcome, repair hours per
accepted outcome that needed repair, and the loaded hourly rate).

Model
-----
Only accepted outcomes count as delivered work::

    baseline_hours  = accepted * baseline_hours_per_outcome
    campaign_hours  = accepted * review_hours_per_outcome
                      + (accepted - merged_without_repair) * repair_hours_per_outcome
    hours_saved     = baseline_hours - campaign_hours
    baseline_cost   = baseline_hours * hourly_rate
    campaign_cost   = settled_spend + campaign_hours * hourly_rate
    net_savings     = baseline_cost - campaign_cost
    roi             = net_savings / campaign_cost

Rates and ratios are ``None`` when their denominator is zero.  All arithmetic
uses :class:`decimal.Decimal`; floats are rejected so results are exact and
deterministic.  Hours and money are rounded half-up to cents, ratios to four
decimal places.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CampaignMetrics",
    "RoiSummary",
    "calculate_campaign_roi",
    "render_roi_markdown",
]

_CENTS = Decimal("0.01")
_RATIO = Decimal("0.0001")
_COUNT_FIELDS = ("outcomes_attempted", "outcomes_accepted", "merged_without_repair")
_DECIMAL_FIELDS = (
    "settled_spend",
    "baseline_hours_per_outcome",
    "review_hours_per_outcome",
    "repair_hours_per_outcome",
    "hourly_rate",
)


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _ratio(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    return (numerator / denominator).quantize(_RATIO, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class CampaignMetrics:
    """Raw inputs for one campaign.

    Decimal fields accept ``Decimal``, ``int`` or numeric ``str`` values and
    are normalized to ``Decimal``.  Raises ``TypeError`` for floats or other
    types and ``ValueError`` for negative or inconsistent values.
    """

    outcomes_attempted: int
    outcomes_accepted: int
    merged_without_repair: int
    settled_spend: Decimal
    baseline_hours_per_outcome: Decimal
    review_hours_per_outcome: Decimal
    hourly_rate: Decimal
    repair_hours_per_outcome: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must not be negative")
        if self.outcomes_accepted > self.outcomes_attempted:
            raise ValueError("outcomes_accepted must not exceed outcomes_attempted")
        if self.merged_without_repair > self.outcomes_accepted:
            raise ValueError("merged_without_repair must not exceed outcomes_accepted")
        for name in _DECIMAL_FIELDS:
            object.__setattr__(self, name, _to_decimal(name, getattr(self, name)))


@dataclass(frozen=True)
class RoiSummary:
    """Campaign ROI compared with doing the accepted work manually."""

    outcomes_attempted: int
    outcomes_accepted: int
    merged_without_repair: int
    acceptance_rate: Decimal | None
    merged_without_repair_rate: Decimal | None
    baseline_hours: Decimal
    campaign_hours: Decimal
    hours_saved: Decimal
    baseline_cost: Decimal
    total_settled_spend: Decimal
    campaign_cost: Decimal
    net_savings: Decimal
    cost_per_accepted_outcome: Decimal | None
    baseline_cost_per_outcome: Decimal
    roi: Decimal | None

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = str(value) if isinstance(value, Decimal) else value
        return result


def calculate_campaign_roi(metrics: CampaignMetrics) -> RoiSummary:
    """Return the :class:`RoiSummary` for ``metrics``."""
    accepted = Decimal(metrics.outcomes_accepted)
    repaired = Decimal(metrics.outcomes_accepted - metrics.merged_without_repair)
    baseline_hours = accepted * metrics.baseline_hours_per_outcome
    campaign_hours = (accepted * metrics.review_hours_per_outcome
                      + repaired * metrics.repair_hours_per_outcome)
    baseline_cost = baseline_hours * metrics.hourly_rate
    campaign_cost = metrics.settled_spend + campaign_hours * metrics.hourly_rate
    net_savings = baseline_cost - campaign_cost
    cost_per_outcome = (
        None if accepted == 0 else _money(metrics.settled_spend / accepted)
    )
    return RoiSummary(
        outcomes_attempted=metrics.outcomes_attempted,
        outcomes_accepted=metrics.outcomes_accepted,
        merged_without_repair=metrics.merged_without_repair,
        acceptance_rate=_ratio(accepted, Decimal(metrics.outcomes_attempted)),
        merged_without_repair_rate=_ratio(Decimal(metrics.merged_without_repair), accepted),
        baseline_hours=_money(baseline_hours),
        campaign_hours=_money(campaign_hours),
        hours_saved=_money(baseline_hours - campaign_hours),
        baseline_cost=_money(baseline_cost),
        total_settled_spend=_money(metrics.settled_spend),
        campaign_cost=_money(campaign_cost),
        net_savings=_money(net_savings),
        cost_per_accepted_outcome=cost_per_outcome,
        baseline_cost_per_outcome=_money(
            metrics.baseline_hours_per_outcome * metrics.hourly_rate
        ),
        roi=_ratio(net_savings, campaign_cost),
    )


def _percent(value: Decimal | None) -> str:
    if value is None:
        return "n/a"
    return f"{(value * 100).quantize(_CENTS, rounding=ROUND_HALF_UP)}%"


def _amount(value: Decimal | None) -> str:
    return "n/a" if value is None else f"{value:,}"


def render_roi_markdown(summary: RoiSummary) -> str:
    """Render ``summary`` as a Markdown report ending with a newline."""
    rows = [
        ("Outcomes attempted", str(summary.outcomes_attempted)),
        ("Outcomes accepted", str(summary.outcomes_accepted)),
        ("Acceptance rate", _percent(summary.acceptance_rate)),
        ("Merged without repair", str(summary.merged_without_repair)),
        ("Merged-without-repair rate", _percent(summary.merged_without_repair_rate)),
        ("Baseline manual hours", _amount(summary.baseline_hours)),
        ("Campaign engineering hours", _amount(summary.campaign_hours)),
        ("Engineering hours saved", _amount(summary.hours_saved)),
        ("Baseline manual cost", _amount(summary.baseline_cost)),
        ("Total settled spend", _amount(summary.total_settled_spend)),
        ("Total campaign cost", _amount(summary.campaign_cost)),
        ("Net savings", _amount(summary.net_savings)),
        ("Cost per accepted outcome", _amount(summary.cost_per_accepted_outcome)),
        ("Baseline cost per outcome", _amount(summary.baseline_cost_per_outcome)),
        ("ROI", _percent(summary.roi)),
    ]
    lines = ["# Campaign ROI", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {label} | {value} |" for label, value in rows)
    return "\n".join(lines) + "\n"
