"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` across a subset of the specification:

* paths and their HTTP methods,
* operation parameters (path-level ones overridden by the operation's own,
  identified by location and name),
* request body schemas, per media type,
* response status codes and their body schemas, per media type.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved.  A change is breaking when a client
written against ``base`` can fail against ``candidate``:

==============================  ==========================================
Breaking                        Non-breaking
==============================  ==========================================
path or method removed          path or method added
required parameter added        optional parameter added, parameter removed
parameter became required
request property added as       request property added as optional,
required, or became required    request property removed
response property removed       response property added
response status code removed    response status code added
enum narrowed (any value        enum widened in a request or parameter
removed, or enum introduced)
enum widened in a response
schema ``type`` changed
==============================  ==========================================

Every :class:`Change` carries a ``location`` naming the field it concerns,
for example ``request[application/json].address.zip``,
``response[200][application/json].items[].id`` or ``parameter[query:limit]``.
Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` is empty for path and method changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """All changes from base to candidate, in deterministic order."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def run(self) -> DiffResult:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self._add("path_removed", True, path, None, "", f"path {path} was removed")
            elif path not in base_paths:
                self._add("path_added", False, path, None, "", f"path {path} was added")
            else:
                self._diff_path(path, base_paths[path], candidate_paths[path])
        return DiffResult(tuple(sorted(self.changes, key=_sort_key)))

    def _add(
        self, kind: str, breaking: bool, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(Change(kind, breaking, path, method, location, message))

    def _diff_path(self, path: str, base_item: object, candidate_item: object) -> None:
        base_item = _mapping(_resolve(self.base, base_item))
        candidate_item = _mapping(_resolve(self.candidate, candidate_item))
        for method in HTTP_METHODS:
            base_op, candidate_op = base_item.get(method), candidate_item.get(method)
            route = f"{method.upper()} {path}"
            if base_op is None and candidate_op is None:
                continue
            if candidate_op is None:
                self._add("method_removed", True, path, method, "", f"operation {route} was removed")
            elif base_op is None:
                self._add("method_added", False, path, method, "", f"operation {route} was added")
            else:
                emit = self._emitter(path, method, route)
                self._diff_parameters(
                    self._parameters(self.base, base_item, base_op),
                    self._parameters(self.candidate, candidate_item, candidate_op),
                    emit,
                )
                self._diff_request(_mapping(base_op), _mapping(candidate_op), emit)
                self._diff_responses(_mapping(base_op), _mapping(candidate_op), emit)

    def _emitter(self, path: str, method: str, route: str) -> Callable[[str, bool, str, str], None]:
        def emit(kind: str, breaking: bool, location: str, detail: str) -> None:
            self._add(kind, breaking, path, method, location, f"{route}: {detail}")

        return emit

    @staticmethod
    def _parameters(document: Mapping, item: Mapping, operation: object) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(location, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), _mapping(operation).get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                name, where = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(where, str):
                    result[(where, name)] = parameter
        return result

    def _diff_parameters(
        self,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
        emit: Callable[[str, bool, str, str], None],
    ) -> None:
        for key in sorted(base_params.keys() | candidate_params.keys()):
            where, name = key
            location = f"parameter[{where}:{name}]"
            label = f"{where} parameter {name!r}"
            base_param, candidate_param = base_params.get(key), candidate_params.get(key)
            if candidate_param is None:
                emit("parameter_removed", False, location, f"{label} was removed")
                continue
            candidate_required = _is_required(candidate_param)
            if base_param is None:
                status = "required" if candidate_required else "optional"
                emit("parameter_added", candidate_required, location, f"{status} {label} was added")
                continue
            if candidate_required and not _is_required(base_param):
                emit("parameter_became_required", True, location, f"{label} became required")
            self._diff_schema(base_param.get("schema"), candidate_param.get("schema"), _REQUEST, location, emit)

    def _diff_request(
        self, base_op: Mapping, candidate_op: Mapping, emit: Callable[[str, bool, str, str], None]
    ) -> None:
        base_body = _mapping(_resolve(self.base, base_op.get("requestBody")))
        candidate_body = _mapping(_resolve(self.candidate, candidate_op.get("requestBody")))
        self._diff_content(base_body, candidate_body, _REQUEST, "request", emit)

    def _diff_responses(
        self, base_op: Mapping, candidate_op: Mapping, emit: Callable[[str, bool, str, str], None]
    ) -> None:
        base_responses = {str(code): body for code, body in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(code): body for code, body in _mapping(candidate_op.get("responses")).items()
        }
        for code in sorted(base_responses.keys() | candidate_responses.keys()):
            location = f"response[{code}]"
            if code not in candidate_responses:
                emit("response_status_removed", True, location, f"response status {code} was removed")
            elif code not in base_responses:
                emit("response_status_added", False, location, f"response status {code} was added")
            else:
                self._diff_content(
                    _mapping(_resolve(self.base, base_responses[code])),
                    _mapping(_resolve(self.candidate, candidate_responses[code])),
                    _RESPONSE,
                    location,
                    emit,
                )

    def _diff_content(
        self,
        base_body: Mapping,
        candidate_body: Mapping,
        direction: str,
        prefix: str,
        emit: Callable[[str, bool, str, str], None],
    ) -> None:
        """Compare the schemas of the media types both bodies declare."""
        base_content = _mapping(base_body.get("content"))
        candidate_content = _mapping(candidate_body.get("content"))
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self._diff_schema(
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                direction,
                f"{prefix}[{media_type}]",
                emit,
            )

    def _diff_schema(
        self,
        base_schema: object,
        candidate_schema: object,
        direction: str,
        location: str,
        emit: Callable[[str, bool, str, str], None],
        active: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        base_schema = _mapping(_resolve(self.base, base_schema))
        candidate_schema = _mapping(_resolve(self.candidate, candidate_schema))
        pair = (id(base_schema), id(candidate_schema))
        if pair in active:  # recursive schema already being compared higher up
            return
        active = active | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            emit("type_changed", True, location, f"{direction} type changed from {base_type!r} to {candidate_type!r}")
        self._diff_enum(base_schema, candidate_schema, direction, location, emit)

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{location}.{name}"
            label = f"{direction} property {field!r}"
            if name not in candidate_props:
                emit("property_removed", direction == _RESPONSE, field, f"{label} was removed")
            elif name not in base_props:
                newly_required = direction == _REQUEST and name in candidate_required
                status = "required" if name in candidate_required else "optional"
                emit("property_added", newly_required, field, f"{status} {label} was added")
            else:
                if direction == _REQUEST and name in candidate_required and name not in base_required:
                    emit("property_became_required", True, field, f"{label} became required")
                self._diff_schema(base_props[name], candidate_props[name], direction, field, emit, active)

        if "items" in base_schema and "items" in candidate_schema:
            self._diff_schema(
                base_schema["items"], candidate_schema["items"], direction, f"{location}[]", emit, active
            )

    @staticmethod
    def _diff_enum(
        base_schema: Mapping,
        candidate_schema: Mapping,
        direction: str,
        location: str,
        emit: Callable[[str, bool, str, str], None],
    ) -> None:
        base_enum, candidate_enum = base_schema.get("enum"), candidate_schema.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if base_enum is None:
            emit("enum_narrowed", True, location, f"{direction} values restricted to {candidate_enum!r}")
            return
        if candidate_enum is None:
            emit("enum_widened", direction == _RESPONSE, location, f"{direction} enum restriction was removed")
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            emit("enum_narrowed", True, location, f"{direction} enum values removed: {removed!r}")
        if added:
            emit("enum_widened", direction == _RESPONSE, location, f"{direction} enum values added: {added!r}")


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (for example from
            :func:`json.loads`).
        candidate: The proposed document, in the same form.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
