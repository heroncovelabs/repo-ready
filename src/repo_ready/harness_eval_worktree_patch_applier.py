"""Validate a git diff and apply it to an evaluation worktree, or refuse it whole.

A Graded evaluation applies an untrusted candidate patch to a checkout of a
public repo or private repo.  The patch is parsed here and applied here (``git``
is never run), so the text that was validated is exactly what gets written.

A patch is rejected, before anything is written, when it:

- names an absolute, drive-qualified, backslashed, ``.``/``..``, control
  character or ``.git`` path, or names one path twice;
- creates, changes or removes a symlink or submodule, or reaches its target
  through a symlink in the worktree;
- carries binary data (binary markers, NUL bytes, invalid UTF-8) or touches a
  file that is not UTF-8 text;
- is malformed or truncated, uses an unsupported feature (copies, combined
  diffs, text before the first ``diff --git`` line), or does not match the
  worktree exactly (no fuzz and no line offsets).

Additions, deletions, modifications, renames and ``100644``/``100755`` mode
changes are supported.  All results are computed in memory first; if a write
then fails, the files already written are restored.  The worktree must not be
modified concurrently.  Only the Python standard library is used and results
are deterministic.
"""

from __future__ import annotations

import os
import re
import stat
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "MAX_FILES",
    "MAX_PATCH_BYTES",
    "FilePatch",
    "Hunk",
    "PatchError",
    "apply_patch",
    "check_patch",
    "evaluate_patch",
    "format_report",
    "parse_patch",
    "validate_path",
]

MAX_PATCH_BYTES = 5 * 1024 * 1024
MAX_FILES = 1000
_MAX_NAME_BYTES = 255

_REGULAR_MODES = ("100644", "100755")
_EMPTY_BLOBS = ("e69de29bb2d1d6434b8b29ae775ad8c2e48c5391", "473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813")
_NULL = "/dev/null"

_HUNK = re.compile(r"@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@(?: .*)?")
_INDEX = re.compile(r"index ([0-9a-f]+)\.\.([0-9a-f]+)(?: (\d+))?")
_SIMILARITY = re.compile(r"(?:dis)?similarity index \d{1,3}%")
_EXTENDED = ("old mode", "new mode", "deleted file mode", "new file mode", "rename from", "rename to")
_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


class PatchError(ValueError):
    """A patch was refused.

    ``code`` is one of ``"path"``, ``"symlink"``, ``"mode"``, ``"binary"``,
    ``"malformed"``, ``"unsupported"``, ``"conflict"``, ``"limit"`` or ``"io"``.
    ``path`` is the repository-relative path concerned, when there is one.
    """

    def __init__(self, code: str, message: str, path: str | None = None) -> None:
        self.code = code
        self.path = path
        super().__init__(message if path is None else f"{message}: {path!r}")


@dataclass(frozen=True)
class Hunk:
    """One hunk; ``old`` and ``new`` are its two sides, line endings included."""

    old_start: int
    new_start: int
    old: tuple[str, ...]
    new: tuple[str, ...]


@dataclass(frozen=True)
class FilePatch:
    """The change to one file.

    ``old_path`` is ``None`` for an addition and ``new_path`` is ``None`` for a
    deletion; they differ for a rename.  ``new_mode`` is set only when the
    patch adds a file or changes its mode.
    """

    old_path: str | None
    new_path: str | None
    new_mode: str | None = None
    hunks: tuple[Hunk, ...] = ()


def validate_path(path: str) -> str:
    """Return ``path`` unchanged if it is a safe repository-relative path."""
    if not path or path.startswith("/") or re.match(r"[A-Za-z]:", path):
        raise PatchError("path", "path must be repository-relative", path)
    if "\\" in path:
        raise PatchError("path", "path must not contain backslashes", path)
    # Cc: control, Cf: invisible formatting, Cs: surrogates.
    if any(unicodedata.category(char) in ("Cc", "Cf", "Cs") for char in path):
        raise PatchError("path", "path contains unprintable characters", path)
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise PatchError("path", "path has an empty, '.' or '..' component", path)
        # Some filesystems ignore case, trailing dots and spaces, or ":stream".
        alias = unicodedata.normalize("NFKC", part).casefold().split(":")[0].rstrip(". ")
        if alias in (".git", "git~1"):
            raise PatchError("path", "path reaches into git metadata", path)
        if len(part.encode("utf-8")) > _MAX_NAME_BYTES:
            raise PatchError("path", "path component is too long", path)
    return path


def _decode(patch: str | bytes) -> str:
    try:
        data = patch.encode("utf-8") if isinstance(patch, str) else bytes(patch)
        if len(data) > MAX_PATCH_BYTES:
            raise PatchError("limit", "patch is too large")
        text = data.decode("utf-8")
    except UnicodeError:
        raise PatchError("binary", "patch is not valid UTF-8") from None
    if "\0" in text:
        raise PatchError("binary", "patch contains NUL bytes")
    if not text.endswith("\n"):
        raise PatchError("malformed", "patch is empty or truncated (no final newline)")
    return text


def _unquote(text: str) -> tuple[str, str]:
    """Decode the C-style quoted name opening ``text``; return it and the rest."""
    out = bytearray()
    index = 1
    while index < len(text):
        char = text[index]
        if char == '"':
            try:
                return out.decode("utf-8"), text[index + 1 :]
            except UnicodeDecodeError:
                raise PatchError("path", "quoted path is not valid UTF-8") from None
        if char != "\\":
            out += char.encode("utf-8")
            index += 1
            continue
        octal = re.match(r"[0-3][0-7]{2}", text[index + 1 : index + 4])
        escape = text[index + 1 : index + 2]
        if octal:
            out.append(int(octal[0], 8))
            index += 4
        elif escape in _ESCAPES:
            out.append(_ESCAPES[escape])
            index += 2
        else:
            break
    raise PatchError("malformed", "badly quoted path")


def _name(text: str) -> str:
    """Decode a whole field holding one, possibly quoted, name."""
    if not text.startswith('"'):
        return text
    name, rest = _unquote(text)
    if rest:
        raise PatchError("malformed", "unexpected text after a quoted path")
    return name


def _side_path(text: str, prefix: str) -> str | None:
    """Return the path on a ``---``/``+++`` line, or ``None`` for ``/dev/null``."""
    if not text.startswith('"'):
        text = text.removesuffix("\t")  # git ends names containing spaces with a tab
    name = _name(text)
    if name == _NULL:
        return None
    if not name.startswith(prefix):
        raise PatchError("path", f"path lacks the {prefix!r} prefix", name)
    return validate_path(name[len(prefix) :])


def _header_names(header: str) -> tuple[str, str] | None:
    """Split the names of a ``diff --git`` line, or ``None`` when ambiguous."""
    if header.startswith('"'):
        first, rest = _unquote(header)
        if not rest.startswith(" "):
            raise PatchError("malformed", "bad diff --git line")
        return first, _name(rest[1:])
    if ' "' in header:
        first, _, second = header.partition(' "')
        return first, _name('"' + second)
    if header.count(" b/") == 1:
        first, _, second = header.partition(" b/")
        return first, "b/" + second
    middle = len(header) // 2  # "a/P b/P": both halves name the same path
    first, second = header[:middle], header[middle + 1 :]
    if header[middle : middle + 1] == " " and first[2:] == second[2:]:
        return first, second
    return None


def _parse_hunk(lines: list[str], index: int) -> tuple[Hunk, int]:
    match = _HUNK.fullmatch(lines[index])
    if match is None:
        raise PatchError("malformed", f"bad hunk header on line {index + 1}")
    old_start, new_start = int(match[1]), int(match[3])
    old_count = 1 if match[2] is None else int(match[2])
    new_count = 1 if match[4] is None else int(match[4])
    index += 1
    old: list[str] = []
    new: list[str] = []
    sides: tuple[list[str], ...] = ()  # sides holding the previous line
    changed = False
    while True:
        line = lines[index] if index < len(lines) else None
        if line is not None and line.startswith("\\ ") and sides:
            for side in sides:
                side[-1] = side[-1][:-1]
            sides = ()
            index += 1
            continue
        if len(old) == old_count and len(new) == new_count:
            break
        tag = "" if line is None else line[:1]
        if tag not in (" ", "+", "-"):
            raise PatchError("malformed", f"truncated or corrupt hunk at line {index + 1}")
        sides = {" ": (old, new), "-": (old,), "+": (new,)}[tag]
        for side in sides:
            if side and not side[-1].endswith("\n"):
                raise PatchError("malformed", "line follows an end-of-file marker")
            side.append(line[1:] + "\n")
        changed = changed or tag != " "
        if len(old) > old_count or len(new) > new_count:
            raise PatchError("malformed", f"hunk is longer than its header at line {index + 1}")
        index += 1
    if not changed:
        raise PatchError("malformed", "hunk changes nothing")
    return Hunk(old_start, new_start, tuple(old), tuple(new)), index


def _check_mode(mode: str) -> str:
    if mode == "120000":
        raise PatchError("symlink", "symlink changes are not allowed")
    if mode not in _REGULAR_MODES:
        raise PatchError("mode", f"unsupported file mode {mode!r}")
    return mode


def _parse_file(lines: list[str], index: int) -> tuple[FilePatch, int]:
    header = lines[index].removeprefix("diff --git ")
    if header == lines[index]:
        raise PatchError("unsupported", f"expected 'diff --git' on line {index + 1}")
    index += 1
    fields: dict[str, str] = {}
    blobs: tuple[str, str] | None = None
    while index < len(lines) and not lines[index].startswith(("diff --git ", "--- ")):
        line = lines[index]
        if line == "GIT binary patch" or line.startswith("Binary files "):
            raise PatchError("binary", "binary patches are not allowed")
        key = next((key for key in _EXTENDED if line.startswith(key + " ")), None)
        index_line = _INDEX.fullmatch(line)
        if key is not None and key not in fields:
            fields[key] = line[len(key) + 1 :]
            if key.endswith("mode"):
                _check_mode(fields[key])
        elif index_line is not None and blobs is None:
            blobs = index_line[1], index_line[2]
            if index_line[3] is not None:
                _check_mode(index_line[3])
        elif not _SIMILARITY.fullmatch(line):
            raise PatchError("unsupported", f"unsupported or corrupt line {index + 1}")
        index += 1

    added = "new file mode" in fields
    deleted = "deleted file mode" in fields
    renamed = "rename from" in fields
    mode_change = "new mode" in fields
    if (
        renamed != ("rename to" in fields)
        or mode_change != ("old mode" in fields)
        or added + deleted + (renamed or mode_change) > 1
        or (renamed and fields["rename from"] == fields["rename to"])
    ):
        raise PatchError("malformed", "inconsistent extended headers")

    names = _header_names(header)
    if renamed:
        old_path = validate_path(_name(fields["rename from"]))
        new_path = validate_path(_name(fields["rename to"]))
        if names is None:  # several " b/" in the line: compare it whole
            matches = header == f"a/{old_path} b/{new_path}"
        else:
            matches = names == (f"a/{old_path}", f"b/{new_path}")
    else:
        if names is None or not names[0].startswith("a/"):
            raise PatchError("path", "bad paths on the diff --git line", header)
        old_path = new_path = validate_path(names[0][2:])
        matches = names[1] == f"b/{new_path}"
    if not matches:
        raise PatchError("path", "diff --git paths disagree", header)

    old_side = None if added else old_path
    new_side = None if deleted else new_path
    hunks: list[Hunk] = []
    if index < len(lines) and lines[index].startswith("--- "):
        if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
            raise PatchError("malformed", "'---' line without a '+++' line")
        sides = _side_path(lines[index][4:], "a/"), _side_path(lines[index + 1][4:], "b/")
        if sides != (old_side, new_side):
            raise PatchError("path", "file header paths disagree", old_path)
        index += 2
        while index < len(lines) and lines[index].startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            hunks.append(hunk)
        if not hunks:
            raise PatchError("malformed", "file header without hunks", old_path)
    else:
        # Without hunks, the blob ids reveal a patch whose body was cut off.
        if added or deleted:
            truncated = blobs is not None and not any(
                empty.startswith(blobs[1 if added else 0]) for empty in _EMPTY_BLOBS
            )
        else:
            truncated = blobs is not None or not (renamed or mode_change)
        if truncated:
            raise PatchError("malformed", "file change has no content", old_path)

    new_mode = fields.get("new file mode", fields.get("new mode"))
    return FilePatch(old_side, new_side, new_mode, tuple(hunks)), index


def _reject_overlaps(files: list[FilePatch]) -> None:
    """Refuse paths named twice, or used both as a file and as a directory."""
    seen: set[str] = set()
    for item in files:
        for path in sorted({p for p in (item.old_path, item.new_path) if p is not None}):
            key = unicodedata.normalize("NFC", path).casefold()
            if key in seen:
                raise PatchError("path", "path is changed more than once", path)
            seen.add(key)
    for key in sorted(seen):
        parts = key.split("/")
        if any("/".join(parts[:end]) in seen for end in range(1, len(parts))):
            raise PatchError("path", "path is both a file and a directory", key)


def parse_patch(patch: str | bytes) -> tuple[FilePatch, ...]:
    """Parse ``patch`` and apply every check that does not need a worktree."""
    lines = _decode(patch)[:-1].split("\n")  # not splitlines(): CR is content
    files: list[FilePatch] = []
    index = 0
    while index < len(lines):
        item, index = _parse_file(lines, index)
        files.append(item)
        if len(files) > MAX_FILES:
            raise PatchError("limit", "patch changes too many files")
    _reject_overlaps(files)
    return tuple(files)


def _lstat(root: Path, relative: str) -> os.stat_result | None:
    """``lstat`` a path, refusing symlinks and non-directories on the way."""
    current = root
    parts = relative.split("/")
    for position, part in enumerate(parts):
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise PatchError("io", f"cannot inspect ({error.strerror})", relative) from None
        if stat.S_ISLNK(info.st_mode):
            raise PatchError("symlink", "path goes through a symlink", relative)
        if position < len(parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise PatchError("conflict", "parent is not a directory", relative)
    return info


def _read(root: Path, relative: str) -> tuple[bytes, int]:
    info = _lstat(root, relative)
    if info is None or not stat.S_ISREG(info.st_mode):
        raise PatchError("conflict", "not an existing regular file", relative)
    try:
        data = (root / relative).read_bytes()
        if b"\0" in data:
            raise PatchError("binary", "target is a binary file", relative)
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise PatchError("binary", "target is not UTF-8 text", relative) from None
    except OSError as error:
        raise PatchError("io", f"cannot read ({error.strerror})", relative) from None
    return data, stat.S_IMODE(info.st_mode)


def _patched(text: str, hunks: tuple[Hunk, ...], path: str) -> str:
    pieces = text.split("\n")
    lines = [piece + "\n" for piece in pieces[:-1]] + ([pieces[-1]] if pieces[-1] else [])
    out: list[str] = []
    done = 0
    for hunk in hunks:
        # An empty side is numbered by the line before it.
        start = hunk.old_start - 1 if hunk.old else hunk.old_start
        end = start + len(hunk.old)
        if start < done or end > len(lines) or tuple(lines[start:end]) != hunk.old:
            raise PatchError("conflict", "hunk does not match the file", path)
        out += lines[done:start]
        if hunk.new_start != len(out) + bool(hunk.new):
            raise PatchError("malformed", "hunk line numbers are inconsistent", path)
        out += hunk.new
        done = end
    out += lines[done:]
    if any(not line.endswith("\n") for line in out[:-1]):
        raise PatchError("conflict", "end-of-file marker is not at the end", path)
    return "".join(out)


# path -> (content, permission bits), or None when the file is absent
_State = dict[str, "tuple[bytes, int] | None"]


def _plan(root: Path, files: tuple[FilePatch, ...]) -> tuple[_State, _State]:
    """Return the current and wanted state of every touched path."""
    before: _State = {}
    after: _State = {}
    for item in files:
        source, target = item.old_path, item.new_path
        data, permissions = b"", 0o644
        if source is not None:
            data, permissions = _read(root, source)
            before[source] = (data, permissions)
        if target is not None and target != source:
            if _lstat(root, target) is not None:
                raise PatchError("conflict", "file already exists", target)
            before[target] = None
        content = _patched(data.decode("utf-8"), item.hunks, source or target).encode("utf-8")
        if source is not None and source != target:
            after[source] = None
        if target is None:
            if content:
                raise PatchError("conflict", "deletion leaves content behind", source)
            continue
        if item.new_mode == "100755":
            permissions = 0o755 if source is None else permissions | 0o111
        elif item.new_mode == "100644" and source is not None:
            permissions &= ~0o111
        after[target] = (content, permissions)
    return before, after


def _store(root: Path, relative: str, state: tuple[bytes, int] | None, made: list[Path]) -> None:
    path = root / relative
    if state is None:
        path.unlink(missing_ok=True)
        return
    _lstat(root, relative)  # re-check for symlinks right before writing
    for parent in reversed(path.relative_to(root).parents[:-1]):
        directory = root / parent
        if not directory.is_dir():
            directory.mkdir()
            made.append(directory)
    # Replacing, not rewriting, leaves other hard links to the old file alone.
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".patch-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(state[0])
        os.chmod(temporary, state[1])
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _prepare(root: str | Path, patch: str | bytes) -> tuple[Path, _State, _State]:
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    root = root.resolve()
    before, after = _plan(root, parse_patch(patch))
    return root, before, after


def check_patch(root: str | Path, patch: str | bytes) -> tuple[str, ...]:
    """Dry run: return the sorted paths ``patch`` would change, writing nothing."""
    return tuple(sorted(_prepare(root, patch)[2]))


def apply_patch(root: str | Path, patch: str | bytes) -> tuple[str, ...]:
    """Apply ``patch`` to the worktree at ``root``; return the changed paths.

    Raises :class:`PatchError` if the patch is refused, leaving files as they
    were, and :class:`NotADirectoryError` if ``root`` is not a directory.
    """
    root, before, after = _prepare(root, patch)
    made: list[Path] = []
    written: list[str] = []
    try:
        for path in sorted(after):
            _store(root, path, after[path], made)
            written.append(path)
    except (OSError, PatchError) as error:
        for done in reversed(written):
            _store(root, done, before[done], [])
        for directory in reversed(made):
            directory.rmdir()
        if isinstance(error, PatchError):
            raise
        raise PatchError("io", f"cannot write ({error.strerror})", path) from None

    # Like git, drop directories emptied by deletions and renames.
    for path in sorted(after):
        if after[path] is None:
            for parent in Path(path).parents[:-1]:
                try:
                    (root / parent).rmdir()
                except OSError:
                    break
    return tuple(sorted(after))


def evaluate_patch(root: str | Path, patch: str | bytes) -> dict:
    """Apply ``patch`` and return the outcome instead of raising on refusal.

    The dict has ``status`` (``"applied"`` or ``"rejected"``),
    ``changed_paths``, ``code``, ``path`` and ``reason``.
    """
    try:
        changed = apply_patch(root, patch)
    except PatchError as error:
        return {"status": "rejected", "changed_paths": [], "code": error.code, "path": error.path, "reason": str(error)}
    return {"status": "applied", "changed_paths": list(changed), "code": None, "path": None, "reason": None}


def format_report(result: dict) -> str:
    """Render an :func:`evaluate_patch` result as signed text for external use."""
    lines = [f"Graded patch evaluation: {result['status']}"]
    if result["status"] == "applied":
        lines.extend(f"- {path!r}" for path in result["changed_paths"])
    else:
        lines.append(f"Reason ({result['code']}): {result['reason']}")
    lines.extend(["", "The Ormas team"])
    return "\n".join(lines) + "\n"
