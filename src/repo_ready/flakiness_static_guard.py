"""Statically flag flaky-test smells in an injected test inventory.

``guardTestFlakiness(records)`` inspects an inventory of test functions --
data the caller already collected -- and never reads, imports, parses or
executes anything from disk.  Each test body is scanned for the usual
sources of non-determinism, and every hit becomes one
:class:`FlakinessFinding`.  Results depend only on the arguments: the same
inventory always yields the same findings in the same order.

Inventory shape
---------------
``records`` is an iterable (never a bare string) of mappings, one per test.
A record accepts these keys and ignores any other:

- ``id`` (also ``name``, ``test`` or ``test_id``): the test's unique name, a
  non-blank string.  The first of those keys that is present is used, so a
  record carrying only ``name`` works as well as one carrying only ``id``;
- ``source`` (also ``code``, ``body`` or ``text``): the test body as ``str``
  or as a sequence of source lines (a list of strings is joined with
  newlines; ``bytes`` are decoded as UTF-8 with replacement).  The first of
  those keys that is present is used, and a record with none of them is
  treated as having an empty body.  CRLF and CR line endings are normalised
  and triple-quoted strings are blanked out, because a line-by-line scan
  cannot tell string content from code -- a docstring mentioning
  ``time.sleep`` is not a smell;
- ``file`` (also ``path`` or ``filename``): optional repository-relative
  POSIX path the test lives in, echoed on its findings;
- ``line``: optional 1-based line number the test starts on; it is validated
  for type and positivity.  Lines reported inside the body always count from
  the first body line as 1, regardless of where the body sits in its file;
- ``fixtures``: optional iterable of fixture names the test depends on;
- ``marks`` (also ``markers`` or ``tags``): optional iterable of pytest-style
  mark names the test carries.

A missing id raises ``TypeError``; a blank or duplicate id raises
``ValueError``.  Tests keep the order in which they are declared, so findings
group by test in inventory order and, within one test, in the order of
:data:`RULES`.

Rules
-----
:data:`WAIT` -- time-based waits: ``time.sleep``, ``asyncio.sleep`` or any
``<module>.sleep(...)``, an ``Event.wait(...)`` without a ``timeout=``
keyword, and polling loops.  A ``threading.Event().wait(...)`` on a fresh
``Event()`` nobody bound to a name is the documented "yield the thread"
idiom and is exempt, and so is a wait that passes an explicit ``timeout=``
keyword (a conditional, bounded wait).  A polling loop is a ``while`` whose
condition tests a readiness predicate -- ``while not is_ready():``,
``while ready is False:``, ``while status() != "done":``, or a bare predicate
call whose name ends in ``_ready``/``_done``/``_complete`` and the like --
together with its loop body.  ``while True:``, ``while running:`` and
``while i < n:`` are ordinary loops and are not reported.
:data:`RANDOM` -- random ordering or data: ``random.shuffle``,
``random.choice`` and the rest of the ``random``, ``secrets`` and ``uuid4``
generators, ``faker`` and ``numpy.random`` calls, and a ``random`` or
``faker`` mark or fixture without a ``seed`` mark or fixture.
:data:`NETWORK` -- network access: HTTP client modules, URL literals
(``http://...``), ``localhost``/``127.0.0.1``/``0.0.0.0`` and
``.example.com``/``.invalid`` host names, and the ``socket`` calls that open
connections or resolve hosts (``socket.socket``, ``socketpair``,
``create_connection``, ``gethostbyname``, ``getaddrinfo``); helpers such as
``socket.gethostname()`` are not reported.
:data:`CLOCK` -- wall-clock reads: ``time.time()``, ``time.monotonic()``,
``time.perf_counter()``, ``datetime.now()``, ``datetime.utcnow()``,
``datetime.today()``, ``datetime.fromtimestamp()`` and similar.
:data:`SHARED_STATE` -- shared mutable state: names from
:data:`SHARED_STATE_NAMES` such as ``global``, ``os.environ`` and ``chdir``;
in-place mutation of a module-level container (a record whose source binds a
list, dict or set literal or a ``defaultdict(...)`` at module level, and a
test that then calls ``.append(...)`` or assigns through ``[...]``); and
in-place mutation of an injected fixture object -- a fixture name from
:data:`FIXTURE_OBJECTS` that is mutated, directly or through a local alias.
A comment that admits the test is flaky (``# flaky: ...``) is reported under
the category its text points at, or :data:`WAIT` when it names none.

Each rule belongs to one category in :data:`CATEGORIES`; a finding's
``severity`` is that category's severity from :data:`SEVERITIES` -- ``"high"``
for ``wait``, ``random``, ``network`` and ``clock``, ``"medium"`` for
``shared_state``.  A test with no smell yields no finding at all.

``evidence`` opens with the stripped source line that tripped the rule, or
the fixture/mark metadata for findings that come from ``fixtures`` or
``marks``.  ``line`` is the 1-based line of that source line, and ``None`` for
findings that come from metadata or a whole-test remark such as a ``# flaky``
comment.  Every finding's ``message`` ends with its ``suggested_fix``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CATEGORIES",
    "FIXTURE_OBJECTS",
    "FlakinessFinding",
    "RULES",
    "SHARED_STATE_NAMES",
    "SEVERITIES",
    "guardTestFlakiness",
]

WAIT = "wait"
RANDOM = "random"
NETWORK = "network"
CLOCK = "clock"
SHARED_STATE = "shared_state"

CATEGORIES = (WAIT, RANDOM, NETWORK, CLOCK, SHARED_STATE)

HIGH = "high"
MEDIUM = "medium"

# Severities from most to least severe.
SEVERITIES = (HIGH, MEDIUM)

# Rule identifiers grouped by the category they belong to.  A finding's
# severity is the severity of its category: HIGH for wait, random, network
# and clock; MEDIUM for shared_state.
RULES_BY_CATEGORY = {
    WAIT: ("implicit-wait", "polling-loop"),
    RANDOM: ("random-source", "unseeded-random"),
    NETWORK: ("network-call", "network-address"),
    CLOCK: ("clock-read",),
    SHARED_STATE: ("shared-state", "shared-mutation", "fixture-mutation"),
}

# Every rule identifier, in the order findings are reported within one test.
RULES = tuple(rule for category in CATEGORIES for rule in RULES_BY_CATEGORY[category])

_SEVERITY_BY_CATEGORY = {
    WAIT: HIGH,
    RANDOM: HIGH,
    NETWORK: HIGH,
    CLOCK: HIGH,
    SHARED_STATE: MEDIUM,
}
_SEVERITY_BY_RULE = {
    rule: _SEVERITY_BY_CATEGORY[category]
    for category, rules in RULES_BY_CATEGORY.items()
    for rule in rules
}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_SUGGESTED_FIX = {
    "implicit-wait": "replace the sleep with an event, condition or explicit synchronisation",
    "polling-loop": "replace the polling loop with an event, queue or condition wait",
    "random-source": "seed, inject or stub the random source so the test is repeatable",
    "unseeded-random": "add a seed fixture so the random data is reproducible",
    "network-call": "stub the network client and assert on the injected response",
    "network-address": "route the address through a fake or injectable endpoint",
    "clock-read": "inject the clock or freeze time at a fixed instant",
    "shared-state": "request a fresh copy of the state through a factory fixture",
    "shared-mutation": "mutate a local copy instead of the shared container",
    "fixture-mutation": "restore the fixture object or build a fresh one per test",
}

_ID_KEYS = ("id", "name", "test", "test_id")
_SOURCE_KEYS = ("source", "code", "body", "text")
_FILE_KEYS = ("file", "path", "filename")
_MARK_KEYS = ("marks", "markers", "tags")

# Names whose mere appearance in code is a shared-state smell.
SHARED_STATE_NAMES = frozenset(
    {
        "global",
        "nonlocal",
        "os.environ",
        "os.putenv",
        "os.unsetenv",
        "os.chdir",
        "os.chmod",
        "os.umask",
        "sys.path",
    }
)

# Fixture names that hand a test an object which can be mutated in place.
FIXTURE_OBJECTS = frozenset(
    {
        "client", "db", "conn", "connection", "session", "cache", "store",
        "registry", "state", "app", "server", "browser", "page", "context",
        "repo", "queue", "stack", "pool", "table",
    }
)
_FIXTURE_EXEMPT = frozenset(
    {
        "monkeypatch", "tmp_path", "tmpdir", "capsys", "capfd", "caplog",
        "request", "recwarn", "pytestconfig", "mocker", "benchmark",
    }
)
_RANDOM_MARKS = frozenset({"random", "faker"})

_WAIT_SLEEP_CALLS = frozenset(
    {"time.sleep", "asyncio.sleep", "gevent.sleep", "eventlet.sleep"}
)
_RANDOM_CALL_LEAVES = frozenset(
    {
        "random", "randint", "randrange", "choice", "choices", "shuffle",
        "sample", "uniform", "gauss", "normalvariate", "triangular",
        "betavariate", "expovariate", "gammavariate", "lognormvariate",
        "randbytes", "getrandbits", "token_bytes", "token_hex",
        "token_urlsafe", "randbelow", "randbits", "uuid1", "uuid3", "uuid4",
        "uuid5",
    }
)
_RANDOM_ROOTS = frozenset({"random", "secrets", "uuid", "faker", "numpy.random"})
_NETWORK_ROOTS = frozenset(
    {
        "requests", "httpx", "aiohttp", "urllib3", "http", "ftplib",
        "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc", "paramiko",
        "dns", "boto3", "websocket", "websockets", "grpc",
    }
)
_NETWORK_SUBMODULES = frozenset({"urllib", "urllib.request"})
_NETWORK_CALLS = frozenset(
    {
        "urlopen", "create_connection", "create_server", "HTTPConnection",
        "HTTPSConnection", "build_opener", "Request", "gethostbyname",
        "getaddrinfo",
    }
)
# ``socket`` calls that open connections or do host lookups.  Pure helpers such
# as ``socket.gethostname()`` and ``socket.getdefaulttimeout()`` touch no
# network and are not reported.
_SOCKET_CALLS = frozenset(
    {
        "socket", "socketpair", "create_connection", "create_server",
        "gethostbyname", "gethostbyname_ex", "getaddrinfo",
    }
)
_ADDRESS_PATTERNS = (
    re.compile(r"\blocalhost\b", re.IGNORECASE),
    re.compile(r"\b127\.0\.0\.1\b"),
    re.compile(r"\b0\.0\.0\.0\b"),
    re.compile(r"\bhttps?://[^\s\"'<>]+", re.IGNORECASE),
    re.compile(r"\b[a-z0-9-]+\.example\.(?:com|org|net)\b", re.IGNORECASE),
    re.compile(r"\b[a-z0-9-]+\.invalid\b", re.IGNORECASE),
)
_CLOCK_CALLS = frozenset(
    {
        "time", "time_ns", "monotonic", "monotonic_ns", "perf_counter",
        "perf_counter_ns", "process_time", "thread_time", "now", "utcnow",
        "today", "fromtimestamp", "utcfromtimestamp", "localtime", "gmtime",
    }
)
_CLOCK_EXEMPT = frozenset({"time.sleep"})

_CALL_RE = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_.]*)\s*\(")
_ASSIGN_RE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=(?!=)\s*(.*)$")
_MODULE_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(.+)$")
_OBJECT_CTOR_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\(.*$")
_CONTAINER_START_RE = re.compile(
    r"^(?:dict\(|set\(|list\(|collections\.\w+\(|defaultdict\(|deque\(|Counter\("
    r"|OrderedDict\(|\[\s*\]?|\{\s*\}?|\{\s*\[|\{\s*['\"])"
)
_MUTATION_METHODS = (
    "append", "extend", "insert", "remove", "pop", "clear", "update",
    "setdefault", "add", "discard", "popitem", "sort", "reverse",
)
_TRIPLE_QUOTE_RE = re.compile(r"(?s)(?<![\"'\\])(\"\"\"|''')(.*?)\1")
_COMMENT_HINT_RE = re.compile(
    r"(?i)\b(flak(?:y|ily|iness|es)?|intermittent\w*|sometimes fails"
    r"|now and then|nondeterministic|non-deterministic)\b"
)
_SEED_IDENT_RE = re.compile(r"(?i)seed")
_POLLING_NAME_RE = re.compile(r"(?i)(?:^|_)(?:ready|done|complete|finished)$")
_POLLING_VERBO_RE = re.compile(
    r"(?i)\b(?:ready|done|complete|finished|status|state|poll)\b"
)
_POLLING_CALL_RE = re.compile(
    r"(?i)^(?:_?is_|_?has_|_?wait_?for_?)?([a-z_][a-z0-9_]*?)"
    r"(?:_ready|_done|_complete|_finished|_open|_closed|_set|_alive)$"
)


@dataclass(frozen=True)
class FlakinessFinding:
    """One flaky-test smell found in a test function.

    ``test_id`` names the test; ``category`` is one of :data:`CATEGORIES`;
    ``rule`` is one of :data:`RULES`; ``severity`` is the rule's severity.
    ``line`` is the 1-based line inside the test body where the smell was
    found, or ``None`` for findings that come from fixtures, marks or a
    whole-test remark rather than a single source line.  ``evidence`` opens
    with the stripped source line (or the metadata) that tripped the rule;
    ``file`` echoes the record's file path when it declared one.
    ``suggested_fix`` is repeated at the end of ``message``.
    """

    test_id: str
    category: str
    rule: str
    severity: str
    message: str
    line: int | None = None
    evidence: tuple[str, ...] = ()
    file: str | None = None
    suggested_fix: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "test_id": self.test_id,
            "category": self.category,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
            "line": self.line,
            "evidence": list(self.evidence),
            "file": self.file,
            "suggested_fix": self.suggested_fix,
        }


@dataclass(frozen=True)
class _Test:
    test_id: str
    lines: tuple[str, ...]
    file: str | None
    fixtures: tuple[str, ...]
    marks: tuple[str, ...]


@dataclass(frozen=True)
class _Hit:
    category: str
    rule: str
    line: int | None
    evidence: str
    detail: str


def guardTestFlakiness(records: Iterable[Mapping[str, object]]) -> list[FlakinessFinding]:
    """Statically flag flaky-test smells in the test inventory ``records``.

    Returns one :class:`FlakinessFinding` per smell found in each test,
    ordered by test inventory order and, within a test, by :data:`RULES`
    (ties by line).  A record with no recognizable smell contributes no
    finding, so an empty or clean inventory yields ``[]``.

    Raises:
        TypeError: ``records`` is not an iterable of mappings, a record is
            not a mapping, has no string id, or carries a malformed ``file``,
            ``line``, ``fixtures``, ``marks`` or source value.
        ValueError: a test id or file path is blank, a test id repeats, the
            source cannot be read, or ``line`` is not a positive integer.
    """
    tests = _normalize_records(records)
    shared_names = _shared_container_names(tests)

    findings: list[FlakinessFinding] = []
    for test in tests:
        hits = _scan_test(test, shared_names)
        findings.extend(_to_findings(test, hits))
    return findings


# ---------------------------------------------------------------------------
# input normalization


def _normalize_records(records: object) -> list[_Test]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings, got " + type(records).__name__)
    normalized: list[_Test] = []
    seen: set[str] = set()
    for record in records:
        test = _normalize_record(record)
        if test.test_id in seen:
            raise ValueError(f"duplicate test id: {test.test_id!r}")
        seen.add(test.test_id)
        normalized.append(test)
    return normalized


def _normalize_record(record: object) -> _Test:
    if not isinstance(record, Mapping):
        raise TypeError("each test record must be a mapping, got " + type(record).__name__)
    raw_id = _first_present(record, _ID_KEYS)
    if not isinstance(raw_id, str):
        raise TypeError("test record must have a string id")
    test_id = raw_id.strip()
    if not test_id:
        raise ValueError("test id must be a non-blank string")

    raw_file = _first_present(record, _FILE_KEYS)
    file: str | None = None
    if raw_file is not None:
        file = _normalize_file(raw_file)

    raw_line = record.get("line")
    if raw_line is not None:
        if isinstance(raw_line, bool) or not isinstance(raw_line, int):
            raise TypeError("line must be a positive integer or None")
        if raw_line < 1:
            raise ValueError("line must be a positive integer")

    source = _read_source(record)
    fixtures = _string_tuple(record.get("fixtures"), "fixtures")
    marks = _string_tuple(_first_present(record, _MARK_KEYS), "marks")
    return _Test(test_id, source or (), file, fixtures, marks)


def _first_present(record: Mapping[str, object], keys: tuple[str, ...]) -> object:
    for key in keys:
        if key in record:
            return record[key]
    return None


def _string_tuple(value: object, what: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Iterable):
        raise TypeError(f"{what} must be an iterable of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{what} must be strings")
        item = item.strip()
        if item:
            items.append(item)
    return tuple(items)


def _normalize_file(raw: object) -> str:
    if not isinstance(raw, str):
        raise TypeError("file must be a string")
    text = raw.strip().replace("\\", "/")
    if not text:
        raise ValueError("file must be a non-blank string")
    if text.startswith("/"):
        raise ValueError("file must be a repository-relative path")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError("file must stay inside the repository")
    return "/".join(parts)


def _read_source(record: Mapping[str, object]) -> tuple[str, ...] | None:
    raw = _first_present(record, _SOURCE_KEYS)
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, (bytearray, Mapping)) or not isinstance(raw, Iterable):
        raise TypeError("source must be a string or a sequence of source lines")
    else:
        parts: list[str] = []
        for item in raw:
            if isinstance(item, bytes):
                item = item.decode("utf-8", errors="replace")
            if not isinstance(item, str):
                raise TypeError("source lines must be strings")
            parts.append(item)
        text = "\n".join(parts)
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return tuple(_blank_triple_quoted(text).split("\n"))


def _blank_triple_quoted(text: str) -> str:
    """Blank out triple-quoted strings, keeping their newlines.

    The replacement is a pair of quotes that matches no rule plus one newline
    per newline that was inside the literal, so line numbers stay aligned.
    """
    return _TRIPLE_QUOTE_RE.sub(lambda m: '""' + "\n" * m.group(2).count("\n"), text)


# ---------------------------------------------------------------------------
# module-level shared containers


def _shared_container_names(tests: list[_Test]) -> frozenset[str]:
    """Names bound at module level to a mutable container or object literal."""
    names: set[str] = set()
    for test in tests:
        for raw in test.lines:
            if not raw.strip() or raw[:1] in (" ", "\t", "\n"):
                continue
            if raw.lstrip().startswith(("#", "@")):
                continue
            match = _MODULE_ASSIGN_RE.match(raw)
            if not match:
                continue
            rhs = match.group(2).strip()
            if _CONTAINER_START_RE.match(rhs) or _is_object_literal(rhs):
                names.add(match.group(1))
    return frozenset(names)


def _is_object_literal(rhs: str) -> bool:
    """Return whether ``rhs`` is a ``SomeClass(...)`` constructor call."""
    match = _OBJECT_CTOR_RE.match(rhs)
    if not match:
        return False
    callee = match.group(1).split(".")[-1]
    return callee[:1].isupper() and any(char.islower() for char in callee)


# ---------------------------------------------------------------------------
# per-test scanning


def _scan_test(test: _Test, shared_names: frozenset[str]) -> list[_Hit]:
    hits: list[_Hit] = []
    hits.extend(_scan_source(test, shared_names))
    hits.extend(_scan_fixture_metadata(test))
    hits.extend(_scan_marks(test))
    hits.extend(_scan_comments(test))

    unique: dict[tuple[str, int | None], _Hit] = {}
    for hit in hits:
        unique.setdefault((hit.rule, hit.line), hit)
    return sorted(unique.values(), key=lambda hit: (_RULE_ORDER[hit.rule], hit.line or 0))


def _scan_source(test: _Test, shared_names: frozenset[str]) -> list[_Hit]:
    hits: list[_Hit] = []
    condition_indices = _polling_conditions(test.lines)
    fixture_objects = _mutable_fixtures(test, shared_names)
    aliases: dict[str, str] = {}
    for index, raw in enumerate(test.lines):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code = _strip_comment(raw)
        if not code:
            continue
        number = index + 1
        if index in condition_indices:
            hits.append(
                _Hit(
                    WAIT,
                    "polling-loop",
                    number,
                    stripped,
                    "polls for a condition instead of waiting on an event",
                )
            )
        hits.extend(_wait_hits(code, stripped, number))
        hits.extend(_random_hits(code, stripped, number))
        hits.extend(_network_hits(code, stripped, number))
        hits.extend(_clock_hits(code, stripped, number))
        hits.extend(
            _shared_state_hits(code, stripped, number, shared_names, fixture_objects, aliases)
        )
    return hits


def _mutable_fixtures(test: _Test, shared_names: frozenset[str]) -> frozenset[str]:
    """Fixture names that name an object which can be mutated in place."""
    names: set[str] = set()
    for name in test.fixtures:
        if name in _FIXTURE_EXEMPT or name in shared_names:
            continue
        if name in FIXTURE_OBJECTS:
            names.add(name)
    return frozenset(names)


_WAIT_SLEEP_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*\.)?sleep$")
_UNCONDITIONAL_WAIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])("
    r"(?:[A-Za-z_][A-Za-z0-9_]*\.)?Event\(\s*\)\.wait"
    r"|[A-Za-z_][A-Za-z0-9_]*\.wait"
    r"|wait"
    r")\s*\("
)


def _wait_hits(code: str, stripped: str, number: int) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _CALL_RE.finditer(code):
        callee = match.group(1)
        if callee in _WAIT_SLEEP_CALLS or _WAIT_SLEEP_RE.match(callee):
            if _is_fresh_event_wait(code, match):
                continue
            hits.append(
                _Hit(
                    WAIT,
                    "implicit-wait",
                    number,
                    stripped,
                    f"waits on wall-clock time via `{callee}`",
                )
            )
    for match in _UNCONDITIONAL_WAIT_RE.finditer(code):
        callee = match.group(1)
        if _is_fresh_event_wait(code, match):
            continue
        if _call_has_timeout(code, match):
            continue
        hits.append(
            _Hit(
                WAIT,
                "implicit-wait",
                number,
                stripped,
                f"blocks on an unconditional wait via `{callee}`",
            )
        )
    return hits


def _is_fresh_event_wait(code: str, match: re.Match[str]) -> bool:
    """Return whether the call is ``Event().wait(...)`` on an anonymous Event.

    ``threading.Event().wait(delay)`` on an Event nobody bound to a name is
    the documented "yield the thread" idiom, not a wall-clock wait.  Both a
    ``CALL_RE`` match (whose group is the callee) and an unconditional-wait
    match (whose group is the ``Event().wait`` form itself) are understood.
    """
    group = match.group(1) if match.re.groups else ""
    if re.search(r"Event\s*\(\s*\)\s*\.\s*wait$", group):
        return True
    prefix = code[: match.start()]
    return re.search(r"(?:threading\.)?Event\s*\(\s*\)\s*\.\s*$", prefix) is not None


def _call_arguments(code: str, match: re.Match[str]) -> str:
    depth = 1
    cursor = match.end()
    while cursor < len(code) and depth:
        char = code[cursor]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        cursor += 1
    return code[match.end() : cursor - 1]


def _call_has_timeout(code: str, match: re.Match[str]) -> bool:
    return re.search(r"\btimeout\s*=", _call_arguments(code, match)) is not None


def _random_hits(code: str, stripped: str, number: int) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _CALL_RE.finditer(code):
        callee = match.group(1)
        root = callee.split(".")[0]
        leaf = callee.rsplit(".", 1)[-1]
        if root in _RANDOM_ROOTS and leaf in _RANDOM_CALL_LEAVES:
            hits.append(
                _Hit(RANDOM, "random-source", number, stripped, f"draws random data via `{callee}`")
            )
        elif callee.startswith(("faker.", "numpy.random.", "np.random.")):
            hits.append(
                _Hit(RANDOM, "random-source", number, stripped, f"draws random data via `{callee}`")
            )
    return hits


def _network_hits(code: str, stripped: str, number: int) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _CALL_RE.finditer(code):
        callee = match.group(1)
        root, _, leaf = callee.rpartition(".")
        module = root.split(".", 1)[0]
        detail = f"performs network I/O via `{callee}`"
        if module in _NETWORK_ROOTS:
            hits.append(_Hit(NETWORK, "network-call", number, stripped, detail))
        elif module == "socket":
            if leaf in _SOCKET_CALLS:
                hits.append(_Hit(NETWORK, "network-call", number, stripped, detail))
        elif module in _NETWORK_SUBMODULES and leaf in _NETWORK_CALLS:
            hits.append(_Hit(NETWORK, "network-call", number, stripped, detail))
        elif leaf in _NETWORK_CALLS or leaf in _SOCKET_CALLS:
            hits.append(_Hit(NETWORK, "network-call", number, stripped, detail))
    for pattern in _ADDRESS_PATTERNS:
        found = pattern.search(stripped)
        if found:
            hits.append(
                _Hit(
                    NETWORK,
                    "network-address",
                    number,
                    stripped,
                    f"references a network address `{found.group(0)}`",
                )
            )
            break
    return hits


def _clock_hits(code: str, stripped: str, number: int) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _CALL_RE.finditer(code):
        callee = match.group(1)
        if callee in _CLOCK_EXEMPT:
            continue
        parts = callee.split(".")
        detail = f"reads the clock via `{callee}`"
        if len(parts) == 2 and parts[0] == "time" and parts[1] in _CLOCK_CALLS:
            hits.append(_Hit(CLOCK, "clock-read", number, stripped, detail))
        elif (
            len(parts) == 3
            and parts[0] == "datetime"
            and parts[1] == "datetime"
            and parts[2] in _CLOCK_CALLS
        ):
            hits.append(_Hit(CLOCK, "clock-read", number, stripped, detail))
        elif len(parts) == 2 and parts[0] == "datetime" and parts[1] in _CLOCK_CALLS:
            hits.append(_Hit(CLOCK, "clock-read", number, stripped, detail))
    return hits


def _shared_state_hits(
    code: str,
    stripped: str,
    number: int,
    shared_names: frozenset[str],
    fixture_objects: frozenset[str],
    aliases: dict[str, str],
) -> list[_Hit]:
    hits: list[_Hit] = []
    for name in sorted(SHARED_STATE_NAMES):
        if _name_in(code, name):
            detail = f"touches shared state `{name}`"
            hits.append(_Hit(SHARED_STATE, "shared-state", number, stripped, detail))
            break
    for name in sorted(shared_names):
        if _mutates_in_place(code, name):
            hits.append(
                _Hit(
                    SHARED_STATE,
                    "shared-mutation",
                    number,
                    stripped,
                    f"mutates the module-level container `{name}` in place",
                )
            )
            break
    for name in sorted(fixture_objects):
        if _mutates_in_place(code, name):
            hits.append(
                _Hit(
                    SHARED_STATE,
                    "fixture-mutation",
                    number,
                    stripped,
                    f"mutates the fixture object `{name}` in place",
                )
            )
            break
    for alias in sorted(aliases):
        if _mutates_in_place(code, alias):
            hits.append(
                _Hit(
                    SHARED_STATE,
                    "fixture-mutation",
                    number,
                    stripped,
                    f"mutates the fixture object `{aliases[alias]}` through the alias `{alias}`",
                )
            )
            break

    assign = _ASSIGN_RE.match(stripped)
    if assign and not stripped.startswith("=="):
        alias, rhs = assign.group(2), assign.group(3).strip()
        for name in sorted(fixture_objects):
            if _aliases(rhs, name):
                aliases[alias] = name
                break
    return hits


def _aliases(rhs: str, name: str) -> bool:
    """Whether ``rhs`` is exactly the bare name ``name`` (an alias, not a copy)."""
    pattern = r"(?<![A-Za-z0-9_.])" + re.escape(name) + r"(?![A-Za-z0-9_])"
    return re.fullmatch(pattern, rhs) is not None


def _scan_fixture_metadata(test: _Test) -> list[_Hit]:
    hits: list[_Hit] = []
    if not test.fixtures:
        return hits
    text = "fixtures: " + ", ".join(test.fixtures)
    has_seed = any(_SEED_IDENT_RE.search(name) for name in test.marks + test.fixtures)
    lowered = {name.lower() for name in test.fixtures}
    if "faker" in lowered and not has_seed:
        hits.append(
            _Hit(
                RANDOM,
                "unseeded-random",
                None,
                text,
                "uses the faker fixture without a seed fixture",
            )
        )
    elif "random" in lowered and not has_seed:
        hits.append(
            _Hit(
                RANDOM,
                "unseeded-random",
                None,
                text,
                "uses the random fixture without a seed fixture",
            )
        )
    return hits


def _scan_marks(test: _Test) -> list[_Hit]:
    hits: list[_Hit] = []
    if not test.marks:
        return hits
    marks = {mark.lower() for mark in test.marks}
    text = "marks: " + ", ".join(test.marks)
    has_seed = any(_SEED_IDENT_RE.search(mark) for mark in test.marks)
    if marks & _RANDOM_MARKS and not has_seed:
        hits.append(
            _Hit(
                RANDOM,
                "unseeded-random",
                None,
                text,
                "carries a random-data mark without a seed mark",
            )
        )
    return hits


def _scan_comments(test: _Test) -> list[_Hit]:
    hits: list[_Hit] = []
    for raw in test.lines:
        stripped = raw.strip()
        if not stripped.startswith("#") or not _COMMENT_HINT_RE.search(stripped):
            continue
        category = _comment_category(stripped) or WAIT
        hits.append(
            _Hit(
                category,
                _first_rule(category),
                None,
                stripped,
                f"comment admits the test is flaky: {stripped}",
            )
        )
    return hits


def _comment_category(stripped: str) -> str | None:
    lowered = stripped.lower()
    if re.search(r"\b(sleep|wait|timeout|timing|race)\b", lowered):
        return WAIT
    if re.search(r"\b(random|shuffle|nondeterministic|non-deterministic)\b", lowered):
        return RANDOM
    if re.search(r"\b(network|internet|online|localhost|http|dns)\b", lowered):
        return NETWORK
    if re.search(r"\b(clock|timestamp)\b|time\.time|now\(", lowered):
        return CLOCK
    if re.search(r"\b(global|shared|singleton|module-level|state)\b", lowered):
        return SHARED_STATE
    return None


# ---------------------------------------------------------------------------
# polling loops


def _polling_conditions(lines: tuple[str, ...]) -> set[int]:
    """Indices of ``while`` headers in ``lines`` that poll a readiness predicate."""
    conditions: set[int] = set()
    for index, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped.startswith("while ") or stripped.startswith("#"):
            continue
        header = _strip_comment(stripped)
        if not header.endswith(":"):
            continue
        condition = header[len("while ") : -1].strip()
        if condition and _is_polling_condition(condition):
            conditions.add(index)
    return conditions


def _is_polling_condition(condition: str) -> bool:
    if condition in ("True", "1", "False", "0"):
        return False
    if condition.startswith("not "):
        return True
    for prefix in ("is ", "is not "):
        if condition.startswith(prefix):
            return True
    if " is " in condition or " is not " in condition:
        return True
    if re.search(r"[<>]|!=|==", condition):
        rest = re.split(r"[<>]|!=|==", condition, maxsplit=1)[1].strip()
        if rest.isdigit():
            return False
        return True
    call = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_.]*)\(\s*\)", condition)
    if call:
        name = call.group(1).rsplit(".", 1)[-1]
        return bool(_POLLING_CALL_RE.match(name) or _POLLING_NAME_RE.search(name))
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", condition):
        return bool(_POLLING_NAME_RE.search(condition))
    if _POLLING_VERBO_RE.search(condition):
        return True
    return False


def _strip_comment(line: str) -> str:
    """Remove a trailing ``#`` comment, leaving string literals alone."""
    quote: str | None = None
    escape = False
    for index, char in enumerate(line):
        if escape:
            escape = False
            continue
        if quote is not None:
            if char == "\\":
                escape = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char == "#":
            return line[:index].rstrip()
    return line.rstrip()


def _name_in(text: str, name: str) -> bool:
    return (
        re.search(r"(?<![A-Za-z0-9_.])" + re.escape(name) + r"(?![A-Za-z0-9_])", text)
        is not None
    )


def _mutates_in_place(code: str, name: str) -> bool:
    base = r"(?<![A-Za-z0-9_.])" + re.escape(name) + r"(?:\s*\[[^\]]*\])*"
    method = "(?:" + "|".join(_MUTATION_METHODS) + ")"
    if re.search(base + r"\s*\.\s*" + method + r"\s*\(", code):
        return True
    if re.search(base + r"\s*(?:\+=|-=|\*=|/=|\|=|&=|\^=)", code):
        return True
    if re.search(base + r"\s*\[[^\]]*\]\s*=(?!=)", code):
        return True
    return False


def _first_rule(category: str) -> str:
    return RULES_BY_CATEGORY[category][0]


def _to_findings(test: _Test, hits: list[_Hit]) -> list[FlakinessFinding]:
    findings: list[FlakinessFinding] = []
    for hit in hits:
        fix = _SUGGESTED_FIX[hit.rule]
        message = f"{test.test_id}: {hit.detail}. Suggested fix: {fix}."
        findings.append(
            FlakinessFinding(
                test_id=test.test_id,
                category=hit.category,
                rule=hit.rule,
                severity=_SEVERITY_BY_RULE[hit.rule],
                message=message,
                line=hit.line,
                evidence=(hit.evidence,),
                file=test.file,
                suggested_fix=fix,
            )
        )
    return findings
