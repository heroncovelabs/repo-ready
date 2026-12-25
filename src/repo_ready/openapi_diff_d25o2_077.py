"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents (both plain mappings, as returned by :func:`json.loads`):

* ``paths`` and their HTTP methods: a removed path or operation is breaking,
  an added one is not.
* Parameters, identified by ``in`` and ``name`` (path-level parameters are
  overridden by the operation's own): a new required parameter, or an
  optional one that became required, is breaking; a new optional or a removed
  parameter is not.  Path parameters are always required.
* ``requestBody``: a body that becomes required is breaking.  Its schemas are
  compared per media type, recursing into ``properties`` and ``items``: a new
  required field, or an optional field that became required, is breaking; a
  new optional field or a removed field is not.
* ``responses`` by status code: a removed status code is breaking, an added
  one is not.  A property removed from a response schema is breaking, an
  added one is not.

Anywhere a schema is compared, a narrowed ``enum`` (values removed, or an
``enum`` introduced) and a changed ``type`` are breaking; a widened ``enum``
is not.  A removed media type is breaking, an added one is not.  Local
``$ref`` pointers such as ``#/components/schemas/User`` are resolved.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``location`` names the changed element within the operation,
    such as ``parameter query.limit``, ``request application/json body.name``
    or ``response 200 application/json body.items[]``; it is ``""`` for path
    and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


_Emit = Callable[[str, str, str, str], None]


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def run(self) -> list[ApiChange]:
        old_paths = _mapping(self.base.get("paths"), "base: 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate: 'paths'")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self._add(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
            elif path not in old_paths:
                self._add(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
            else:
                self._diff_path(path, old_paths[path], new_paths[path])
        return self.changes

    def _add(
        self, severity: str, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(severity, kind, path, method, location, message))

    def _diff_path(self, path: str, old_item: object, new_item: object) -> None:
        old_item = _mapping(old_item, f"base: path item {path!r}")
        new_item = _mapping(new_item, f"candidate: path item {path!r}")
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self._add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif old_op is None:
                self._add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            else:
                old_op = _mapping(old_op, f"base: operation {route}")
                new_op = _mapping(new_op, f"candidate: operation {route}")

                def emit(severity: str, kind: str, location: str, message: str) -> None:
                    self._add(severity, kind, path, method, location, f"{route}: {message}")

                self._diff_parameters(
                    self._parameters(self.base, old_item, old_op),
                    self._parameters(self.candidate, new_item, new_op),
                    emit,
                )
                self._diff_request_body(old_op.get("requestBody"), new_op.get("requestBody"), emit)
                self._diff_responses(old_op.get("responses"), new_op.get("responses"), emit)

    def _parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[str, Mapping]:
        """Map ``"<in>.<name>"`` to the effective parameter of ``operation``."""
        result: dict[str, Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry), "parameter")
                result[f"{parameter.get('in')}.{parameter.get('name')}"] = parameter
        return result

    def _diff_parameters(
        self, old: dict[str, Mapping], new: dict[str, Mapping], emit: _Emit
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter {key}"
            if key not in new:
                emit(NON_BREAKING, "parameter_removed", location, f"parameter {key} was removed")
                continue
            new_required = _parameter_required(new[key])
            if key not in old:
                if new_required:
                    emit(BREAKING, "required_parameter_added", location,
                         f"required parameter {key} was added")
                else:
                    emit(NON_BREAKING, "optional_parameter_added", location,
                         f"optional parameter {key} was added")
                continue
            if new_required and not _parameter_required(old[key]):
                emit(BREAKING, "parameter_became_required", location,
                     f"parameter {key} became required")
            self._diff_schema(
                old[key].get("schema"), new[key].get("schema"), location, "request", emit, set()
            )

    def _diff_request_body(self, old: object, new: object, emit: _Emit) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if new is None:
            return
        new = _mapping(new, "candidate: requestBody")
        new_required = new.get("required") is True
        if old is None:
            if new_required:
                emit(BREAKING, "required_request_body_added", "request",
                     "a required request body was added")
            return
        old = _mapping(old, "base: requestBody")
        if new_required and old.get("required") is not True:
            emit(BREAKING, "request_body_became_required", "request",
                 "the request body became required")
        self._diff_content(old.get("content"), new.get("content"), "request", "request", emit)

    def _diff_responses(self, old: object, new: object, emit: _Emit) -> None:
        old_responses = {str(code): body for code, body in _mapping(old, "responses").items()}
        new_responses = {str(code): body for code, body in _mapping(new, "responses").items()}
        for code in sorted(old_responses.keys() | new_responses.keys()):
            location = f"response {code}"
            if code not in new_responses:
                emit(BREAKING, "response_removed", location, f"response {code} was removed")
            elif code not in old_responses:
                emit(NON_BREAKING, "response_added", location, f"response {code} was added")
            else:
                old_body = _mapping(_resolve(self.base, old_responses[code]), location)
                new_body = _mapping(_resolve(self.candidate, new_responses[code]), location)
                self._diff_content(
                    old_body.get("content"), new_body.get("content"), location, "response", emit
                )

    def _diff_content(
        self, old: object, new: object, prefix: str, direction: str, emit: _Emit
    ) -> None:
        old_content = _mapping(old, f"{prefix} content")
        new_content = _mapping(new, f"{prefix} content")
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = f"{prefix} {media_type}"
            if media_type not in new_content:
                emit(BREAKING, "media_type_removed", location, f"{location} was removed")
            elif media_type not in old_content:
                emit(NON_BREAKING, "media_type_added", location, f"{location} was added")
            else:
                self._diff_schema(
                    _mapping(old_content[media_type], location).get("schema"),
                    _mapping(new_content[media_type], location).get("schema"),
                    f"{location} body",
                    direction,
                    emit,
                    set(),
                )

    def _diff_schema(
        self,
        old: object,
        new: object,
        location: str,
        direction: str,
        emit: _Emit,
        seen: set[tuple[str, str]],
    ) -> None:
        refs = (_ref(old), _ref(new))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return

        if "type" in old and "type" in new and old["type"] != new["type"]:
            emit(BREAKING, "type_changed", location,
                 f"{location} type changed from {old['type']!r} to {new['type']!r}")
        self._diff_enum(old.get("enum"), new.get("enum"), location, emit)

        old_props = _mapping(old.get("properties"), f"{location} properties")
        new_props = _mapping(new.get("properties"), f"{location} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                severity = BREAKING if direction == "response" else NON_BREAKING
                emit(severity, "property_removed", field, f"{field} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    emit(BREAKING, "required_property_added", field,
                         f"required field {field} was added")
                else:
                    emit(NON_BREAKING, "optional_property_added", field,
                         f"optional field {field} was added")
            else:
                if direction == "request" and name in new_required - old_required:
                    emit(BREAKING, "property_became_required", field,
                         f"{field} became required")
                self._diff_schema(
                    old_props[name], new_props[name], field, direction, emit, seen
                )

        if "items" in old and "items" in new:
            self._diff_schema(
                old["items"], new["items"], f"{location}[]", direction, emit, seen
            )

    def _diff_enum(self, old: object, new: object, location: str, emit: _Emit) -> None:
        if new is None:
            return
        new_values = {_canonical(value) for value in new}
        if old is None:
            emit(BREAKING, "enum_narrowed", location, f"{location} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old}
        removed = sorted(old_values - new_values)
        added = sorted(new_values - old_values)
        if removed:
            emit(BREAKING, "enum_narrowed", location,
                 f"{location} enum values removed: {', '.join(removed)}")
        if added:
            emit(NON_BREAKING, "enum_widened", location,
                 f"{location} enum values added: {', '.join(added)}")


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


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


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI documents ``base`` and ``candidate``.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared element is malformed or a ``$ref`` is not
            local, circular, or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(sorted(_Differ(base, candidate).run(), key=_sort_key)))
