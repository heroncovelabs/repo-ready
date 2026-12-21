"""Compare two candidate task harnesses on paired Graded eval tasks.

Both harnesses run the same eval tasks, for example on a public repo and a
private repo, so every task yields one pass/fail pair.  :func:`compare_harnesses`
runs two checks on those pairs:

* McNemar's test on the discordant pairs (exact two-sided binomial p-value and
  the continuity-corrected chi-square statistic), and
* a seeded paired bootstrap of the pass-rate delta (harness B minus harness A)
  with a percentile confidence interval.

Everything is pure standard library and deterministic: the bootstrap uses a
local :class:`random.Random` seeded by the caller.  Invalid input raises
``TypeError`` or ``ValueError``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_ALPHA = 0.05
DEFAULT_SEED = 0


@dataclass(frozen=True)
class McNemarResult:
    """McNemar counts and p-values for paired pass/fail outcomes.

    ``a_only`` counts tasks only harness A passed, ``b_only`` only harness B.
    """

    both_pass: int
    both_fail: int
    a_only: int
    b_only: int
    statistic: float
    p_value_exact: float


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap of the pass-rate delta (B minus A)."""

    observed_delta: float
    ci_low: float
    ci_high: float
    confidence: float
    n_resamples: int
    seed: int


@dataclass(frozen=True)
class ComparisonReport:
    """Combined McNemar and bootstrap verdict for two harnesses."""

    n_tasks: int
    rate_a: float
    rate_b: float
    mcnemar: McNemarResult
    bootstrap: BootstrapResult
    alpha: float
    significant: bool
    winner: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict with stable keys."""
        return {
            "n_tasks": self.n_tasks,
            "rate_a": self.rate_a,
            "rate_b": self.rate_b,
            "mcnemar": {
                "both_pass": self.mcnemar.both_pass,
                "both_fail": self.mcnemar.both_fail,
                "a_only": self.mcnemar.a_only,
                "b_only": self.mcnemar.b_only,
                "statistic": self.mcnemar.statistic,
                "p_value_exact": self.mcnemar.p_value_exact,
            },
            "bootstrap": {
                "observed_delta": self.bootstrap.observed_delta,
                "ci_low": self.bootstrap.ci_low,
                "ci_high": self.bootstrap.ci_high,
                "confidence": self.bootstrap.confidence,
                "n_resamples": self.bootstrap.n_resamples,
                "seed": self.bootstrap.seed,
            },
            "alpha": self.alpha,
            "significant": self.significant,
            "winner": self.winner,
        }


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _check_unit(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return number


def _pair_outcomes(
    outcomes_a: Mapping[str, bool], outcomes_b: Mapping[str, bool]
) -> list[tuple[bool, bool]]:
    for label, outcomes in (("outcomes_a", outcomes_a), ("outcomes_b", outcomes_b)):
        if not isinstance(outcomes, Mapping):
            raise TypeError(f"{label} must be a mapping of task id to bool")
        for task_id, passed in outcomes.items():
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"{label} task ids must be non-empty strings")
            if not isinstance(passed, bool):
                raise TypeError(f"{label}[{task_id!r}] must be a bool")
    if set(outcomes_a) != set(outcomes_b):
        missing = sorted(set(outcomes_a) ^ set(outcomes_b))
        raise ValueError(f"harnesses are not paired; unmatched tasks: {missing}")
    if not outcomes_a:
        raise ValueError("at least one paired task is required")
    return [(outcomes_a[key], outcomes_b[key]) for key in sorted(outcomes_a)]


def exact_binomial_two_sided(successes: int, trials: int) -> float:
    """Two-sided exact p-value for ``successes`` of ``trials`` at p = 0.5."""
    _check_int("trials", trials, 0)
    _check_int("successes", successes, 0)
    if successes > trials:
        raise ValueError("successes must not exceed trials")
    if trials == 0:
        return 1.0
    tail = min(successes, trials - successes)
    total = sum(math.comb(trials, k) for k in range(tail + 1))
    return min(1.0, 2.0 * total / 2**trials)


def mcnemar_test(pairs: Sequence[tuple[bool, bool]]) -> McNemarResult:
    """Run McNemar's test on ``(a_passed, b_passed)`` pairs."""
    if not pairs:
        raise ValueError("at least one paired task is required")
    both_pass = sum(1 for a, b in pairs if a and b)
    both_fail = sum(1 for a, b in pairs if not a and not b)
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if b and not a)
    discordant = a_only + b_only
    if discordant == 0:
        statistic = 0.0
    else:
        statistic = max(abs(a_only - b_only) - 1, 0) ** 2 / discordant
    return McNemarResult(
        both_pass=both_pass,
        both_fail=both_fail,
        a_only=a_only,
        b_only=b_only,
        statistic=statistic,
        p_value_exact=exact_binomial_two_sided(a_only, discordant),
    )


def bootstrap_delta(
    pairs: Sequence[tuple[bool, bool]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BootstrapResult:
    """Paired bootstrap of the pass-rate delta (B minus A), percentile CI."""
    if not pairs:
        raise ValueError("at least one paired task is required")
    _check_int("n_resamples", n_resamples, 1)
    _check_int("seed", seed, -(2**63))
    level = _check_unit("confidence", confidence)
    diffs = [int(b) - int(a) for a, b in pairs]
    n = len(diffs)
    rng = random.Random(seed)
    deltas = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_resamples)
    )
    tail = (1.0 - level) / 2.0
    low_index = min(n_resamples - 1, max(0, math.floor(tail * n_resamples)))
    high_index = min(
        n_resamples - 1, max(0, math.ceil((1.0 - tail) * n_resamples) - 1)
    )
    return BootstrapResult(
        observed_delta=sum(diffs) / n,
        ci_low=deltas[low_index],
        ci_high=deltas[high_index],
        confidence=level,
        n_resamples=n_resamples,
        seed=seed,
    )


def compare_harnesses(
    outcomes_a: Mapping[str, bool],
    outcomes_b: Mapping[str, bool],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> ComparisonReport:
    """Compare harness A and B on the same Graded tasks.

    A harness is declared the winner only when McNemar's exact p-value is below
    ``alpha`` *and* the bootstrap interval excludes zero; otherwise the winner
    is ``"tie"``.
    """
    significance = _check_unit("alpha", alpha)
    pairs = _pair_outcomes(outcomes_a, outcomes_b)
    mcnemar = mcnemar_test(pairs)
    boot = bootstrap_delta(
        pairs, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    n = len(pairs)
    significant = mcnemar.p_value_exact < significance and (
        boot.ci_low > 0.0 or boot.ci_high < 0.0
    )
    winner = "tie"
    if significant:
        winner = "B" if boot.observed_delta > 0 else "A"
    return ComparisonReport(
        n_tasks=n,
        rate_a=sum(1 for a, _ in pairs if a) / n,
        rate_b=sum(1 for _, b in pairs if b) / n,
        mcnemar=mcnemar,
        bootstrap=boot,
        alpha=significance,
        significant=significant,
        winner=winner,
    )
