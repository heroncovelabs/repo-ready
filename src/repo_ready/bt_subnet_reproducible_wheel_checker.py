"""Verify that two builds of the same wheel are byte-for-byte reproducible.

``check_reproducible_wheels`` takes two wheel builds (paths or raw bytes) and
reports:

- the SHA-256 digest of each wheel and whether the digests match;
- whether both wheels contain the same ordered list of members;
- whether every member of each wheel carries one shared ZIP timestamp, the
  usual sign that the build honoured ``SOURCE_DATE_EPOCH``;
- whether that timestamp is the same in both builds and, when an expected
  ``SOURCE_DATE_EPOCH`` is supplied, whether it matches that epoch.

ZIP timestamps have two-second resolution and cannot predate 1980, so the
expected epoch is converted with the same clamping and rounding that build
backends apply.  The check works the same in a public repo or a private repo
and only reads the wheels; nothing is extracted to disk.  Results are fully
determined by the inputs, so the report can back a Graded delivery.  Invalid
inputs raise ``WheelCheckError`` whose message names only the failing
argument, never wheel contents.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SIGNATURE = "The Ormas team"

ZipTimestamp = tuple[int, int, int, int, int, int]
WheelSource = Path | bytes

_ZIP_MIN = (1980, 1, 1, 0, 0, 0)
_ZIP_MAX_YEAR = 2107


class WheelCheckError(ValueError):
    """Raised when a wheel or ``SOURCE_DATE_EPOCH`` value cannot be checked."""


@dataclass(frozen=True)
class WheelBuild:
    """Facts read from one wheel build."""

    sha256: str
    members: tuple[str, ...]
    timestamps: tuple[ZipTimestamp, ...]

    @property
    def timestamp(self) -> ZipTimestamp | None:
        """The single timestamp shared by every member, or ``None`` if mixed."""
        return self.timestamps[0] if len(self.timestamps) == 1 else None


@dataclass(frozen=True)
class WheelReport:
    """Outcome of comparing two wheel builds.

    ``issues`` lists every reproducibility problem in a stable order; an empty
    tuple means the builds are reproducible.
    """

    build_a: WheelBuild
    build_b: WheelBuild
    expected_timestamp: ZipTimestamp | None
    issues: tuple[str, ...]

    @property
    def digests_match(self) -> bool:
        """True when both wheels have the same SHA-256 digest."""
        return self.build_a.sha256 == self.build_b.sha256

    @property
    def reproducible(self) -> bool:
        """True when no reproducibility issue was found."""
        return not self.issues


def parse_source_date_epoch(value: str | int) -> int:
    """Return ``value`` as a validated ``SOURCE_DATE_EPOCH`` integer.

    Strings must be plain ASCII decimal digits, as the reproducible-builds
    specification requires; integers must be non-negative.
    """
    if isinstance(value, bool):
        raise WheelCheckError("source_date_epoch must be an integer, not a bool")
    if isinstance(value, int):
        epoch = value
    elif isinstance(value, str):
        text = value.strip()
        if not (text.isascii() and text.isdigit()):
            raise WheelCheckError("source_date_epoch must be a decimal integer")
        epoch = int(text)
    else:
        raise WheelCheckError("source_date_epoch must be a str or int")
    if epoch < 0:
        raise WheelCheckError("source_date_epoch must not be negative")
    return epoch


def epoch_to_zip_timestamp(epoch: str | int) -> ZipTimestamp:
    """Convert ``SOURCE_DATE_EPOCH`` to the timestamp a ZIP entry would store.

    The result is in UTC, clamped up to 1980-01-01 and rounded down to an even
    second.  Epochs past the last year a ZIP header can hold are rejected.
    """
    seconds = parse_source_date_epoch(epoch)
    try:
        moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise WheelCheckError("source_date_epoch is out of range") from exc
    if moment.year > _ZIP_MAX_YEAR:
        raise WheelCheckError("source_date_epoch is beyond the ZIP date range")
    stamp: ZipTimestamp = (
        moment.year,
        moment.month,
        moment.day,
        moment.hour,
        moment.minute,
        moment.second - moment.second % 2,
    )
    return max(stamp, _ZIP_MIN)


def read_wheel(source: WheelSource, label: str = "wheel") -> WheelBuild:
    """Read the digest, member names and distinct timestamps of one wheel."""
    data = _load_bytes(source, label)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise WheelCheckError(f"{label} is not a readable wheel archive") from exc
    if not infos:
        raise WheelCheckError(f"{label} contains no members")
    return WheelBuild(
        sha256=hashlib.sha256(data).hexdigest(),
        members=tuple(info.filename for info in infos),
        timestamps=tuple(sorted({info.date_time for info in infos})),
    )


def check_reproducible_wheels(
    wheel_a: WheelSource,
    wheel_b: WheelSource,
    source_date_epoch: str | int | None = None,
) -> WheelReport:
    """Compare two wheel builds and return a ``WheelReport``."""
    expected = (
        None if source_date_epoch is None else epoch_to_zip_timestamp(source_date_epoch)
    )
    build_a = read_wheel(wheel_a, "wheel_a")
    build_b = read_wheel(wheel_b, "wheel_b")

    issues: list[str] = []
    if build_a.sha256 != build_b.sha256:
        issues.append(
            f"SHA-256 digests differ: wheel_a {build_a.sha256}, wheel_b {build_b.sha256}"
        )
    if build_a.members != build_b.members:
        issues.append("member lists differ in names or order")
    for label, build in (("wheel_a", build_a), ("wheel_b", build_b)):
        if build.timestamp is None:
            issues.append(
                f"{label} has {len(build.timestamps)} distinct member timestamps;"
                " SOURCE_DATE_EPOCH was not applied consistently"
            )
    if (
        build_a.timestamp is not None
        and build_b.timestamp is not None
        and build_a.timestamp != build_b.timestamp
    ):
        issues.append(
            f"member timestamps differ: wheel_a {_format_stamp(build_a.timestamp)},"
            f" wheel_b {_format_stamp(build_b.timestamp)}"
        )
    if expected is not None:
        for label, build in (("wheel_a", build_a), ("wheel_b", build_b)):
            if build.timestamp is not None and build.timestamp != expected:
                issues.append(
                    f"{label} timestamp {_format_stamp(build.timestamp)} does not"
                    f" match SOURCE_DATE_EPOCH {_format_stamp(expected)}"
                )

    return WheelReport(build_a, build_b, expected, tuple(issues))


def format_report(report: WheelReport) -> str:
    """Render ``report`` as plain text signed by ``SIGNATURE``."""
    status = "reproducible" if report.reproducible else "NOT reproducible"
    lines = [
        f"Graded wheel reproducibility check: {status}",
        f"wheel_a sha256: {report.build_a.sha256}",
        f"wheel_b sha256: {report.build_b.sha256}",
    ]
    if report.expected_timestamp is not None:
        lines.append(f"SOURCE_DATE_EPOCH: {_format_stamp(report.expected_timestamp)}")
    lines.extend(f"- {issue}" for issue in report.issues)
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"


def _load_bytes(source: WheelSource, label: str) -> bytes:
    """Return the raw bytes of ``source``, which is a path or wheel bytes."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, Path):
        try:
            return source.read_bytes()
        except OSError as exc:
            raise WheelCheckError(f"{label} could not be read") from exc
    raise WheelCheckError(f"{label} must be a Path or bytes")


def _format_stamp(stamp: ZipTimestamp) -> str:
    """Format a ZIP timestamp as an ISO-8601 UTC string."""
    return "{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}Z".format(*stamp)
