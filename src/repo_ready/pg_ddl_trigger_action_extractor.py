"""Extract event timing, target table and referenced columns from trigger DDL.

Pure standard library and purely static: the SQL is tokenised and parsed, never
executed.  The accepted input is a *normalized* PostgreSQL trigger definition,
such as the text returned by ``pg_get_triggerdef`` or found in a schema dump of
a public repo or private repo::

    CREATE TRIGGER audit_price BEFORE UPDATE OF price, qty ON public.items
        FOR EACH ROW WHEN ((old.price IS DISTINCT FROM new.price))
        EXECUTE FUNCTION audit.log_change()

The grammar understood is::

    CREATE [OR REPLACE] [CONSTRAINT] TRIGGER name
        {BEFORE | AFTER | INSTEAD OF} event [OR event ...]
        ON table
        [FROM referenced_table]
        [NOT DEFERRABLE | [DEFERRABLE] [INITIALLY {IMMEDIATE | DEFERRED}]]
        [REFERENCING {OLD | NEW} TABLE [AS] name [...]]
        [FOR [EACH] {ROW | STATEMENT}]
        [WHEN (condition)]
        EXECUTE {FUNCTION | PROCEDURE} function_name (arguments)

where ``event`` is ``INSERT``, ``UPDATE [OF column [, ...]]``, ``DELETE`` or
``TRUNCATE``.  Unquoted identifiers are folded to lower case and double-quoted
identifiers keep their exact spelling, as in PostgreSQL.

:func:`extract_trigger_action` parses one definition and
:func:`extract_trigger_actions` parses every ``;``-separated definition in a
script.  Malformed or semantically invalid definitions raise
:class:`TriggerDefinitionError`; non-string input raises :class:`TypeError`.

The Ormas team
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "TriggerAction",
    "TriggerDefinitionError",
    "extract_trigger_action",
    "extract_trigger_actions",
]

TIMINGS = ("BEFORE", "AFTER", "INSTEAD OF")
EVENTS = ("INSERT", "UPDATE", "DELETE", "TRUNCATE")
# PostgreSQL reserved words that delimit trigger clauses and so can never be
# bare (unquoted) identifiers.
_RESERVED_WORDS = frozenset({"AND", "FOR", "FROM", "INITIALLY", "NOT", "ON", "OR", "WHEN"})

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
    | (?P<line_comment>--[^\n]*)
    | (?P<block_comment>/\*.*?\*/)
    | (?P<quoted>"(?:[^"]|"")*")
    | (?P<string>'(?:[^']|'')*')
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<symbol>::|<>|!=|>=|<=|\S)
    """,
    re.VERBOSE | re.DOTALL,
)


class TriggerDefinitionError(ValueError):
    """Raised when a trigger definition cannot be parsed or is invalid."""


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    position: int

    @property
    def keyword(self) -> str:
        """Upper-cased text of a bare word, or ``""`` for any other token."""
        return self.text.upper() if self.kind == "word" else ""

    @property
    def identifier(self) -> str:
        """The PostgreSQL identifier this token spells (folded or unquoted)."""
        if self.kind == "quoted":
            return self.text[1:-1].replace('""', '"')
        return self.text.lower()


@dataclass(frozen=True)
class TriggerAction:
    """Structured view of one trigger definition.

    ``update_columns`` lists the ``UPDATE OF`` columns in declaration order;
    ``when_columns`` lists the ``OLD``/``NEW`` columns used by the ``WHEN``
    condition; ``referenced_columns`` is their sorted, de-duplicated union.
    """

    name: str
    timing: str
    events: tuple[str, ...]
    table: str
    level: str
    function: str
    update_columns: tuple[str, ...] = ()
    when_columns: tuple[str, ...] = ()
    referenced_columns: tuple[str, ...] = ()
    referenced_table: str | None = None
    is_constraint: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly mapping with deterministic list values."""
        return {
            "name": self.name,
            "timing": self.timing,
            "events": list(self.events),
            "table": self.table,
            "level": self.level,
            "function": self.function,
            "update_columns": list(self.update_columns),
            "when_columns": list(self.when_columns),
            "referenced_columns": list(self.referenced_columns),
            "referenced_table": self.referenced_table,
            "is_constraint": self.is_constraint,
        }


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None or (match.lastgroup == "symbol" and match.group() in "\"'"):
            raise TriggerDefinitionError(f"unterminated quoted text at offset {position}")
        if match.lastgroup == "symbol" and sql.startswith("/*", position):
            raise TriggerDefinitionError(f"unterminated block comment at offset {position}")
        kind = match.lastgroup or ""
        if kind not in ("space", "line_comment", "block_comment"):
            tokens.append(_Token(kind, match.group(), position))
        position = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if token.text == "(":
            depth += 1
        elif token.text == ")":
            depth -= 1
        if token.text == ";" and depth == 0:
            if current:
                statements.append(current)
            current = []
        else:
            current.append(token)
    if current:
        statements.append(current)
    return statements


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._index = 0

    def _peek(self, offset: int = 0) -> _Token | None:
        index = self._index + offset
        return self._tokens[index] if index < len(self._tokens) else None

    def _describe(self) -> str:
        token = self._peek()
        return "end of input" if token is None else f"{token.text!r} at offset {token.position}"

    def _accept(self, *keywords: str) -> bool:
        for offset, keyword in enumerate(keywords):
            token = self._peek(offset)
            if token is None or token.keyword != keyword:
                return False
        self._index += len(keywords)
        return True

    def _expect(self, *keywords: str) -> None:
        if not self._accept(*keywords):
            raise TriggerDefinitionError(f"expected {' '.join(keywords)}, found {self._describe()}")

    def _accept_symbol(self, symbol: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "symbol" and token.text == symbol:
            self._index += 1
            return True
        return False

    def _expect_symbol(self, symbol: str) -> None:
        if not self._accept_symbol(symbol):
            raise TriggerDefinitionError(f"expected {symbol!r}, found {self._describe()}")

    def _identifier(self, what: str) -> str:
        token = self._peek()
        if (
            token is None
            or token.kind not in ("word", "quoted")
            or token.identifier == ""
            or token.keyword in _RESERVED_WORDS
        ):
            raise TriggerDefinitionError(f"expected {what}, found {self._describe()}")
        self._index += 1
        return token.identifier

    def _qualified_name(self, what: str) -> str:
        parts = [self._identifier(what)]
        while self._accept_symbol("."):
            parts.append(self._identifier(what))
        if len(parts) > 3:
            raise TriggerDefinitionError(f"{what} has too many name parts: {'.'.join(parts)}")
        return ".".join(parts)

    def _balanced_group(self, what: str) -> list[_Token]:
        """Consume a parenthesised group and return the tokens inside it."""
        self._expect_symbol("(")
        start = self._index
        depth = 1
        while depth:
            token = self._peek()
            if token is None:
                raise TriggerDefinitionError(f"unbalanced parentheses in {what}")
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
            self._index += 1
        return self._tokens[start : self._index - 1]

    def parse(self) -> TriggerAction:
        self._expect("CREATE")
        self._accept("OR", "REPLACE")
        is_constraint = self._accept("CONSTRAINT")
        self._expect("TRIGGER")
        name = self._identifier("trigger name")

        timing = self._timing()
        events, update_columns = self._events()
        self._expect("ON")
        table = self._qualified_name("table name")

        referenced_table: str | None = None
        level = "STATEMENT"
        when_columns: tuple[str, ...] = ()
        while not self._accept("EXECUTE"):
            if self._accept("FROM"):
                referenced_table = self._qualified_name("referenced table name")
            elif self._accept("NOT", "DEFERRABLE") or self._accept("DEFERRABLE"):
                pass
            elif self._accept("INITIALLY"):
                if not (self._accept("IMMEDIATE") or self._accept("DEFERRED")):
                    raise TriggerDefinitionError(
                        f"expected IMMEDIATE or DEFERRED, found {self._describe()}"
                    )
            elif self._accept("REFERENCING"):
                self._transition_tables()
            elif self._accept("FOR"):
                self._accept("EACH")
                if self._accept("ROW"):
                    level = "ROW"
                elif self._accept("STATEMENT"):
                    level = "STATEMENT"
                else:
                    raise TriggerDefinitionError(f"expected ROW or STATEMENT, found {self._describe()}")
            elif self._accept("WHEN"):
                when_columns = _when_columns(self._balanced_group("WHEN condition"))
            else:
                raise TriggerDefinitionError(f"unexpected {self._describe()}")

        if not (self._accept("FUNCTION") or self._accept("PROCEDURE")):
            raise TriggerDefinitionError(f"expected FUNCTION or PROCEDURE, found {self._describe()}")
        function = self._qualified_name("function name")
        self._balanced_group("function arguments")
        if self._peek() is not None:
            raise TriggerDefinitionError(f"unexpected trailing {self._describe()}")

        _validate(timing, events, level, update_columns, when_columns, is_constraint)
        return TriggerAction(
            name=name,
            timing=timing,
            events=events,
            table=table,
            level=level,
            function=function,
            update_columns=update_columns,
            when_columns=when_columns,
            referenced_columns=tuple(sorted(set(update_columns) | set(when_columns))),
            referenced_table=referenced_table,
            is_constraint=is_constraint,
        )

    def _timing(self) -> str:
        if self._accept("INSTEAD", "OF"):
            return "INSTEAD OF"
        for timing in ("BEFORE", "AFTER"):
            if self._accept(timing):
                return timing
        raise TriggerDefinitionError(f"expected BEFORE, AFTER or INSTEAD OF, found {self._describe()}")

    def _events(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        events: list[str] = []
        update_columns: list[str] = []
        while True:
            token = self._peek()
            event = token.keyword if token is not None else ""
            if event not in EVENTS:
                raise TriggerDefinitionError(f"expected trigger event, found {self._describe()}")
            if event in events:
                raise TriggerDefinitionError(f"duplicate trigger event {event}")
            self._index += 1
            events.append(event)
            if event == "UPDATE" and self._accept("OF"):
                update_columns.append(self._identifier("column name"))
                while self._accept_symbol(","):
                    update_columns.append(self._identifier("column name"))
            if not self._accept("OR"):
                break
        if len(set(update_columns)) != len(update_columns):
            raise TriggerDefinitionError("duplicate column in UPDATE OF list")
        ordered = tuple(event for event in EVENTS if event in events)
        return ordered, tuple(update_columns)

    def _transition_tables(self) -> None:
        seen: set[str] = set()
        while True:
            token = self._peek()
            kind = token.keyword if token is not None else ""
            if kind not in ("OLD", "NEW"):
                break
            if kind in seen:
                raise TriggerDefinitionError(f"duplicate REFERENCING {kind} TABLE")
            seen.add(kind)
            self._index += 1
            self._expect("TABLE")
            self._accept("AS")
            self._identifier("transition table name")
        if not seen:
            raise TriggerDefinitionError(f"expected OLD or NEW, found {self._describe()}")


def _when_columns(tokens: list[_Token]) -> tuple[str, ...]:
    """Return the sorted columns referenced as ``OLD.col`` / ``NEW.col``."""
    if not tokens:
        raise TriggerDefinitionError("WHEN condition is empty")
    columns: set[str] = set()
    for index in range(len(tokens) - 2):
        record, dot, column = tokens[index : index + 3]
        if (
            record.keyword in ("OLD", "NEW")
            and dot.text == "."
            and column.kind in ("word", "quoted")
            and not (index > 0 and tokens[index - 1].text == ".")
        ):
            columns.add(column.identifier)
    return tuple(sorted(columns))


def _validate(
    timing: str,
    events: tuple[str, ...],
    level: str,
    update_columns: tuple[str, ...],
    when_columns: tuple[str, ...],
    is_constraint: bool,
) -> None:
    if timing == "INSTEAD OF":
        if level != "ROW":
            raise TriggerDefinitionError("INSTEAD OF triggers must be FOR EACH ROW")
        if update_columns:
            raise TriggerDefinitionError("INSTEAD OF triggers cannot have column lists")
    if "TRUNCATE" in events and level == "ROW":
        raise TriggerDefinitionError("TRUNCATE triggers must be FOR EACH STATEMENT")
    if when_columns and level != "ROW":
        raise TriggerDefinitionError("statement-level WHEN conditions cannot reference OLD or NEW")
    if is_constraint and (timing != "AFTER" or level != "ROW"):
        raise TriggerDefinitionError("constraint triggers must be AFTER ... FOR EACH ROW")


def _parse_statements(sql: str) -> list[list[_Token]]:
    if not isinstance(sql, str):
        raise TypeError(f"trigger definition must be a str, not {type(sql).__name__}")
    statements = _split_statements(_tokenize(sql))
    if not statements:
        raise TriggerDefinitionError("trigger definition is empty")
    return statements


def extract_trigger_action(sql: str) -> TriggerAction:
    """Parse exactly one trigger definition (an optional trailing ``;`` is allowed)."""
    statements = _parse_statements(sql)
    if len(statements) != 1:
        raise TriggerDefinitionError(f"expected one trigger definition, found {len(statements)}")
    return _Parser(statements[0]).parse()


def extract_trigger_actions(sql: str) -> tuple[TriggerAction, ...]:
    """Parse every ``;``-separated trigger definition in ``sql``, in source order."""
    return tuple(_Parser(statement).parse() for statement in _parse_statements(sql))
