"""Forecast required worker concurrency for a queue of repo jobs.

The model answers one operational question: how many workers must be running
so that a queue of jobs (public repo checks, private repo checks and Graded
runs) drains without a growing backlog?

Inputs are deliberately simple and observable:

* ``arrival_rates`` -- queue arrival rates in jobs per minute, one sample per
  observation window (for example one sample per five-minute window).  The
  forecast uses the rolling peak: the highest mean arrival rate over any
  window of ``window`` consecutive samples.
* ``durations`` -- observed job durations in minutes.  The forecast uses the
  median duration, which is robust against a few very slow jobs.

Required concurrency is the offered load ``peak arrival rate * median
duration`` (jobs in flight on average at the peak) rounded up to a whole
number of workers, with a floor of one worker whenever there is any work.

Everything here is pure standard library, deterministic and side-effect free:
the same inputs always produce the same :class:`CapacityForecast`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: Queue lanes the forecast can report on.  ``Graded`` runs are the
#: acceptance-graded lane; the other two are the public repo and private repo
#: lanes.
LANES: tuple[str, ...] = ("public repo", "private repo", "Graded")

#: Default number of consecutive samples that form one rolling peak window.
DEFAULT_WINDOW = 3

#: Default ceiling on workers a single forecast may recommend.
DEFAULT_MAX_WORKERS = 64


@dataclass(frozen=True)
class CapacityForecast:
    """Forecast of the worker concurrency a queue needs at its peak.

    ``peak_arrival_rate`` is the rolling peak in jobs per minute,
    ``median_duration`` the median job duration in minutes and
    ``required_workers`` the recommended worker count.  ``offered_load`` is
    the unrounded product of the two, and ``utilisation`` is the offered load
    divided by ``required_workers`` (so it is at most 1.0).
    """

    lane: str
    samples: int
    window: int
    peak_arrival_rate: float
    median_duration: float
    offered_load: float
    required_workers: int
    utilisation: float
    capped: bool

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly mapping of the forecast."""
        return {
            "lane": self.lane,
            "samples": self.samples,
            "window": self.window,
            "peak_arrival_rate": self.peak_arrival_rate,
            "median_duration": self.median_duration,
            "offered_load": self.offered_load,
            "required_workers": self.required_workers,
            "utilisation": self.utilisation,
            "capped": self.capped,
        }


def rolling_peak(values: Sequence[float], window: int) -> float:
    """Return the highest mean over any ``window`` consecutive ``values``.

    ``values`` must be a non-empty sequence of finite, non-negative numbers
    and ``window`` a positive integer no larger than ``len(values)``.  A
    ``window`` of 1 therefore returns the plain maximum sample.
    """
    samples = _number_sequence(values, "values")
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError("window must be an integer")
    if window < 1:
        raise ValueError("window must be at least 1")
    if window > len(samples):
        raise ValueError("window must not exceed the number of samples")
    running = math.fsum(samples[:window])
    best = running / window
    for index in range(window, len(samples)):
        running += samples[index] - samples[index - window]
        best = max(best, running / window)
    return best


def median(values: Sequence[float]) -> float:
    """Return the median of ``values`` (mean of the two middle samples).

    ``values`` must be a non-empty sequence of finite, non-negative numbers.
    """
    samples = sorted(_number_sequence(values, "values"))
    middle = len(samples) // 2
    if len(samples) % 2:
        return samples[middle]
    return (samples[middle - 1] + samples[middle]) / 2.0


def forecast_capacity(
    arrival_rates: Sequence[float],
    durations: Sequence[float],
    *,
    lane: str = "public repo",
    window: int = DEFAULT_WINDOW,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> CapacityForecast:
    """Forecast required worker concurrency for one queue lane.

    ``arrival_rates`` are jobs per minute per observation window and
    ``durations`` are job durations in minutes.  The rolling peak arrival rate
    over ``window`` samples is multiplied by the median duration and rounded
    up to whole workers, never below one and never above ``max_workers``.

    Raises ``TypeError`` for non-numeric samples or non-integer ``window`` /
    ``max_workers``, and ``ValueError`` for empty or negative samples, a
    ``window`` outside ``1..len(arrival_rates)``, ``max_workers`` below 1, or
    an unknown ``lane``.
    """
    if not isinstance(lane, str) or lane not in LANES:
        raise ValueError(f"lane must be one of {', '.join(LANES)}")
    if isinstance(max_workers, bool) or not isinstance(max_workers, int):
        raise TypeError("max_workers must be an integer")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    peak = rolling_peak(arrival_rates, window)
    duration = median(durations)
    offered_load = peak * duration
    if offered_load <= 0:
        required = 1
    else:
        required = max(1, math.ceil(offered_load - 1e-12))
    capped = required > max_workers
    required = min(required, max_workers)
    return CapacityForecast(
        lane=lane,
        samples=len(arrival_rates),
        window=window,
        peak_arrival_rate=peak,
        median_duration=duration,
        offered_load=offered_load,
        required_workers=required,
        utilisation=offered_load / required,
        capped=capped,
    )


def forecast_lanes(
    arrival_rates: dict[str, Sequence[float]],
    durations: dict[str, Sequence[float]],
    *,
    window: int = DEFAULT_WINDOW,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> tuple[CapacityForecast, ...]:
    """Forecast every lane present in both mappings, ordered by :data:`LANES`.

    Raises ``ValueError`` when the two mappings do not cover the same lanes or
    name a lane outside :data:`LANES`.
    """
    if not isinstance(arrival_rates, dict) or not isinstance(durations, dict):
        raise TypeError("arrival_rates and durations must be mappings")
    if set(arrival_rates) != set(durations):
        raise ValueError("arrival_rates and durations must cover the same lanes")
    unknown = sorted(set(arrival_rates) - set(LANES))
    if unknown:
        raise ValueError(f"unknown lane: {', '.join(unknown)}")
    return tuple(
        forecast_capacity(
            arrival_rates[lane],
            durations[lane],
            lane=lane,
            window=window,
            max_workers=max_workers,
        )
        for lane in LANES
        if lane in arrival_rates
    )


def render_forecast(forecasts: Iterable[CapacityForecast]) -> str:
    """Render forecasts as a short plain-text report signed by the team."""
    lines = ["Worker concurrency forecast", ""]
    for forecast in forecasts:
        if not isinstance(forecast, CapacityForecast):
            raise TypeError("forecasts must contain only CapacityForecast instances")
        lines.append(
            f"{forecast.lane}: peak {forecast.peak_arrival_rate:.2f} jobs/min, "
            f"median {forecast.median_duration:.2f} min, "
            f"workers {forecast.required_workers}"
            + (" (capped)" if forecast.capped else "")
        )
    lines.extend(["", "-- The Ormas team"])
    return "\n".join(lines)


def _number_sequence(values: object, name: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a sequence of numbers")
    samples: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} entries must be numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} entries must be finite")
        if number < 0:
            raise ValueError(f"{name} entries must be non-negative")
        samples.append(number)
    if not samples:
        raise ValueError(f"{name} must not be empty")
    return samples
