"""Deterministic classifier for test runner exit codes.

When the Graded harness runs acceptance tests in a public repo or a private
repo, the runner's exit status alone decides how the run is reported.
``classify_exit_code`` maps that status to one outcome:

- ``green``: every collected test passed (exit code 0);
- ``assertion_failure``: tests ran and at least one failed (exit code 1);
- ``collection_error``: tests could not be collected or run as asked, i.e.
  interrupted, internal error, usage error or no tests collected (2 to 5);
- ``timeout``: the harness reported a timeout, ``timeout(1)`` exited with
  124, or the runner was ended by ``SIGKILL``, ``SIGTERM`` or ``SIGALRM``
  (either as a negative ``subprocess`` return code or as ``128 + signal``);
- ``runtime_unavailable``: the runner could not be started (126 not
  executable, 127 command not found).

Exit codes are plain ``int`` values; anything else raises ``TypeError``, and
values outside the range a process can report, or codes with no known
meaning, raise ``ValueError`` rather than being guessed at.
"""

from __future__ import annotations

import signal
from dataclasses import dataclass

GREEN = "green"
ASSERTION_FAILURE = "assertion_failure"
COLLECTION_ERROR = "collection_error"
TIMEOUT = "timeout"
RUNTIME_UNAVAILABLE = "runtime_unavailable"

CATEGORIES: tuple[str, ...] = (
    GREEN,
    ASSERTION_FAILURE,
    COLLECTION_ERROR,
    TIMEOUT,
    RUNTIME_UNAVAILABLE,
)

# Shell conventions: 128 + n means "killed by signal n".
SIGNAL_EXIT_OFFSET = 128
MIN_SIGNAL_RETURN_CODE = -64
MAX_EXIT_CODE = 255

TIMEOUT_SIGNALS: tuple[int, ...] = (
    int(signal.SIGALRM),
    int(signal.SIGKILL),
    int(signal.SIGTERM),
)

EXIT_CODE_REASONS: dict[int, tuple[str, str]] = {
    0: (GREEN, "all tests passed"),
    1: (ASSERTION_FAILURE, "tests ran and at least one failed"),
    2: (COLLECTION_ERROR, "test run was interrupted, typically by a collection error"),
    3: (COLLECTION_ERROR, "test runner hit an internal error"),
    4: (COLLECTION_ERROR, "test runner was invoked with invalid usage"),
    5: (COLLECTION_ERROR, "no tests were collected"),
    124: (TIMEOUT, "test command exceeded its time limit"),
    126: (RUNTIME_UNAVAILABLE, "test runner is not executable"),
    127: (RUNTIME_UNAVAILABLE, "test runner command was not found"),
}


@dataclass(frozen=True)
class ExitCodeClassification:
    """Outcome of :func:`classify_exit_code`.

    ``category`` is one of :data:`CATEGORIES`, ``exit_code`` echoes the input
    and ``reason`` is a short, human-readable explanation.
    """

    category: str
    exit_code: int
    reason: str

    @property
    def is_green(self) -> bool:
        """Whether the run passed cleanly."""
        return self.category == GREEN


def classify_exit_code(exit_code: int, *, timed_out: bool = False) -> ExitCodeClassification:
    """Classify a test runner exit code.

    ``timed_out`` lets the harness report a timeout it enforced itself; it
    takes precedence over the exit code, which must still be valid.
    """
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise TypeError(f"exit_code must be int, not {type(exit_code).__name__}")
    if not isinstance(timed_out, bool):
        raise TypeError(f"timed_out must be bool, not {type(timed_out).__name__}")
    if not MIN_SIGNAL_RETURN_CODE <= exit_code <= MAX_EXIT_CODE:
        raise ValueError(
            f"exit_code must be between {MIN_SIGNAL_RETURN_CODE} and {MAX_EXIT_CODE},"
            f" got {exit_code}"
        )

    if timed_out:
        return ExitCodeClassification(TIMEOUT, exit_code, "harness reported a timeout")
    known = EXIT_CODE_REASONS.get(exit_code)
    if known is not None:
        category, reason = known
        return ExitCodeClassification(category, exit_code, reason)
    signal_number = _signal_number(exit_code)
    if signal_number in TIMEOUT_SIGNALS:
        name = signal.Signals(signal_number).name
        return ExitCodeClassification(TIMEOUT, exit_code, f"test runner was terminated by {name}")
    raise ValueError(f"unrecognised exit code {exit_code}")


def _signal_number(exit_code: int) -> int | None:
    """Return the signal encoded in an exit code, or ``None`` if there is none."""
    if exit_code < 0:
        return -exit_code
    if exit_code > SIGNAL_EXIT_OFFSET:
        return exit_code - SIGNAL_EXIT_OFFSET
    return None
