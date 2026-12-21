"""Simulate recurring subnet Gamma emission allocations against Graded demand.

Inputs
------
:class:`GammaScenario` describes a recurring monthly emission, the expected
monthly Graded task volume for public repo and private repo work, the emission
units allocated per task, and optional month-over-month change rates.

Model
-----
For month ``n`` (starting at 1)::

    emission  = floor_to_unit(monthly_emission * (1 + emission_change_rate) ** (n - 1))
    tasks     = floor(base_tasks * (1 + volume_growth_rate) ** (n - 1))
    available = carried_in + emission

``carried_in`` is the previous month's unallocated emission when
``carry_over_unallocated`` is true, otherwise zero.

Only whole tasks are funded.  When ``available`` covers the demand, every task
is funded.  Otherwise each repo class is first funded pro rata (rounded down);
the remainder then funds one more task per class, largest fractional share
first (public repo wins ties), and finally as many further tasks as it covers,
in the same order.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Amounts have at most nine decimal places.  Only
the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import ROUND_DOWN, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "GammaScenario",
    "MonthlyAllocation",
    "SimulationResult",
    "simulate_allocations",
    "render_allocation_markdown",
]

_UNIT = Decimal("0.000000001")
_RATIO = Decimal("0.0001")
_PRECISION = 100
_MAX_AMOUNT = Decimal("1000000000000000000")
_MAX_TASKS = 1_000_000_000
_MAX_MONTHS = 120


def _to_decimal(name: str, value: object, low: Decimal, high: Decimal) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    with localcontext(Context(prec=_PRECISION)):
        rounded = number.quantize(_UNIT, rounding=ROUND_DOWN)
        if rounded != number:
            raise ValueError(f"{name} must have at most nine decimal places")
        return rounded + 0  # turns -0 into 0


def _check_int(name: str, value: object, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")


def _plain(value: object) -> object:
    return format(value, "f") if isinstance(value, Decimal) else value


@dataclass(frozen=True)
class GammaScenario:
    """Inputs for one simulation.

    Decimal fields accept ``Decimal``, ``int`` or numeric ``str`` values and
    are normalized to ``Decimal``.  Change rates are fractions between -1 and
    1 (``"0.05"`` means five percent growth per month).  Raises ``TypeError``
    for floats or other wrong types and ``ValueError`` for out-of-range values.
    """

    monthly_emission: Decimal
    public_repo_tasks: int
    private_repo_tasks: int
    public_repo_task_allocation: Decimal
    private_repo_task_allocation: Decimal
    months: int = 12
    emission_change_rate: Decimal = Decimal("0")
    volume_growth_rate: Decimal = Decimal("0")
    carry_over_unallocated: bool = False

    def __post_init__(self) -> None:
        _check_int("public_repo_tasks", self.public_repo_tasks, 0, _MAX_TASKS)
        _check_int("private_repo_tasks", self.private_repo_tasks, 0, _MAX_TASKS)
        _check_int("months", self.months, 1, _MAX_MONTHS)
        if not isinstance(self.carry_over_unallocated, bool):
            raise TypeError("carry_over_unallocated must be a bool")
        bounds = {
            "monthly_emission": (Decimal("0"), _MAX_AMOUNT),
            "public_repo_task_allocation": (_UNIT, _MAX_AMOUNT),
            "private_repo_task_allocation": (_UNIT, _MAX_AMOUNT),
            "emission_change_rate": (Decimal("-1"), Decimal("1")),
            "volume_growth_rate": (Decimal("-1"), Decimal("1")),
        }
        for name, (low, high) in bounds.items():
            object.__setattr__(self, name, _to_decimal(name, getattr(self, name), low, high))


@dataclass(frozen=True)
class MonthlyAllocation:
    """Allocation outcome for one month.

    ``coverage`` is funded tasks over requested tasks, rounded down to four
    decimal places, or ``None`` when no tasks are requested.
    """

    month: int
    emission: Decimal
    carried_in: Decimal
    public_repo_requested: int
    private_repo_requested: int
    public_repo_funded: int
    private_repo_funded: int
    public_repo_allocated: Decimal
    private_repo_allocated: Decimal
    unallocated: Decimal
    shortfall: Decimal
    coverage: Decimal | None

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return {item.name: _plain(getattr(self, item.name)) for item in fields(self)}


@dataclass(frozen=True)
class SimulationResult:
    """Monthly rows plus totals over the whole horizon.

    ``total_shortfall`` sums each month's unfunded demand; unfunded tasks do
    not roll into later months.  ``first_shortfall_month`` is ``None`` when
    every requested task is funded.
    """

    months: tuple[MonthlyAllocation, ...]
    total_emission: Decimal
    total_allocated: Decimal
    total_shortfall: Decimal
    final_unallocated: Decimal
    total_requested_tasks: int
    total_funded_tasks: int
    coverage: Decimal | None
    first_shortfall_month: int | None

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = {item.name: _plain(getattr(self, item.name)) for item in fields(self)}
        result["months"] = [row.to_dict() for row in self.months]
        return result


def _coverage(funded: int, requested: int) -> Decimal | None:
    if requested == 0:
        return None
    return (Decimal(funded) / Decimal(requested)).quantize(_RATIO, rounding=ROUND_DOWN)


def _fund(
    available: Decimal, requested: tuple[int, int], costs: tuple[Decimal, Decimal]
) -> list[int]:
    """Return funded ``[public repo, private repo]`` task counts."""
    demand = requested[0] * costs[0] + requested[1] * costs[1]
    if available >= demand:
        return list(requested)
    # Integer arithmetic on the smallest unit keeps the pro rata shares exact.
    available_units = int(available / _UNIT)
    demand_units = int(demand / _UNIT)
    shares = [divmod(count * available_units, demand_units) for count in requested]
    funded = [whole for whole, _ in shares]
    left = available - funded[0] * costs[0] - funded[1] * costs[1]
    order = sorted((0, 1), key=lambda index: (-shares[index][1], index))
    for index in order:
        if funded[index] < requested[index] and costs[index] <= left:
            funded[index] += 1
            left -= costs[index]
    for index in order:
        extra = min(requested[index] - funded[index], int(left // costs[index]))
        funded[index] += extra
        left -= extra * costs[index]
    return funded


def simulate_allocations(scenario: GammaScenario) -> SimulationResult:
    """Return the month-by-month :class:`SimulationResult` for ``scenario``."""
    with localcontext(Context(prec=_PRECISION)):
        costs = (scenario.public_repo_task_allocation, scenario.private_repo_task_allocation)
        zero = Decimal("0").quantize(_UNIT)
        emission_factor = volume_factor = Decimal(1)
        carried = total_emission = total_allocated = total_shortfall = zero
        total_requested = total_funded = 0
        first_shortfall = None
        rows = []
        for month in range(1, scenario.months + 1):
            emission = (scenario.monthly_emission * emission_factor).quantize(
                _UNIT, rounding=ROUND_DOWN
            )
            requested = (
                int(scenario.public_repo_tasks * volume_factor),
                int(scenario.private_repo_tasks * volume_factor),
            )
            available = carried + emission
            funded = _fund(available, requested, costs)
            public_allocated = funded[0] * costs[0]
            private_allocated = funded[1] * costs[1]
            unallocated = available - public_allocated - private_allocated
            shortfall = (
                (requested[0] - funded[0]) * costs[0]
                + (requested[1] - funded[1]) * costs[1]
            )
            rows.append(MonthlyAllocation(
                month=month,
                emission=emission,
                carried_in=carried,
                public_repo_requested=requested[0],
                private_repo_requested=requested[1],
                public_repo_funded=funded[0],
                private_repo_funded=funded[1],
                public_repo_allocated=public_allocated,
                private_repo_allocated=private_allocated,
                unallocated=unallocated,
                shortfall=shortfall,
                coverage=_coverage(sum(funded), sum(requested)),
            ))
            total_emission += emission
            total_allocated += public_allocated + private_allocated
            total_shortfall += shortfall
            total_requested += sum(requested)
            total_funded += sum(funded)
            if first_shortfall is None and sum(funded) < sum(requested):
                first_shortfall = month
            carried = unallocated if scenario.carry_over_unallocated else zero
            emission_factor *= 1 + scenario.emission_change_rate
            volume_factor *= 1 + scenario.volume_growth_rate
        return SimulationResult(
            months=tuple(rows),
            total_emission=total_emission,
            total_allocated=total_allocated,
            total_shortfall=total_shortfall,
            final_unallocated=rows[-1].unallocated,
            total_requested_tasks=total_requested,
            total_funded_tasks=total_funded,
            coverage=_coverage(total_funded, total_requested),
            first_shortfall_month=first_shortfall,
        )


def render_allocation_markdown(result: SimulationResult) -> str:
    """Render ``result`` as a Markdown report ending with a newline."""
    lines = [
        "# Subnet Gamma Graded allocation simulation",
        "",
        "| Month | Emission | Carried in | Public repo funded | Private repo funded "
        "| Unallocated | Shortfall | Coverage |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in result.months:
        cells = (
            row.month,
            _plain(row.emission),
            _plain(row.carried_in),
            f"{row.public_repo_funded}/{row.public_repo_requested}",
            f"{row.private_repo_funded}/{row.private_repo_requested}",
            _plain(row.unallocated),
            _plain(row.shortfall),
            "n/a" if row.coverage is None else _plain(row.coverage),
        )
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    first = result.first_shortfall_month
    lines.extend([
        "",
        f"- Total emission: {_plain(result.total_emission)}",
        f"- Total allocated: {_plain(result.total_allocated)}",
        f"- Total shortfall: {_plain(result.total_shortfall)}",
        f"- Final unallocated: {_plain(result.final_unallocated)}",
        f"- Graded tasks funded: {result.total_funded_tasks}/{result.total_requested_tasks}",
        f"- First shortfall month: {'none' if first is None else first}",
        "",
        "Prepared by The Ormas team.",
    ])
    return "\n".join(lines) + "\n"
