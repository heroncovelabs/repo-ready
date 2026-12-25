"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec,
``paths`` -> HTTP methods -> parameters, request body schemas and response
status codes and schemas, and returns an :class:`OpenApiDiff` holding sorted
:class:`ApiChange` records plus a ``has_breaking_changes`` gate verdict.

Breaking changes are the ones that can fail an existing client:

* a removed path, operation, response status code or media type;
* a new required parameter or request field, or an existing one that became
  required (including a request body that became required);
* a request enum that lost values (narrowed) or a response enum that gained
  values the client does not know;
* a removed response property, or one that is no longer required;
* a changed schema ``type``.

The reverse changes (added paths, operations, status codes, optional
parameters and fields, response properties, removed request fields and so on)
are non-breaking.  Removed parameters are not reported.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
and recursive schemas are visited once.  Change records are sorted by path,
method in :data:`HTTP_METHODS` order, location and kind, so the result
depends only on the documents' contents.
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
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` points inside the operation, for example
    ``request.body.application/json.address.zip`` or ``responses.200``, and
    is ``""`` for path and operation changes.
    """

    kind: str
    severity: str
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
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


_Emit = Callable[[str, str, str, str], None]


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers until a non-reference mapping is reached."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            raise ValueError(f"cannot resolve $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"cannot resolve $ref {ref!r}")
            target = target[part]
        node = target
    return node if isinstance(node, Mapping) else {}


def _enum_keys(schema: Mapping) -> dict[str, object] | None:
    if "enum" not in schema:
        return None
    return {json.dumps(value, sort_keys=True): value for value in schema["enum"]}


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def run(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self._add("path_removed", BREAKING, path, None, "", f"path {path} was removed")
            elif path not in base_paths:
                self._add("path_added", NON_BREAKING, path, None, "", f"path {path} was added")
            else:
                self._compare_path(path, base_paths[path], candidate_paths[path])

    def _add(
        self, kind: str, severity: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(kind, severity, path, method, location, message))

    def _compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        base_item = _resolve(self.base, base_item)
        candidate_item = _resolve(self.candidate, candidate_item)
        for method in HTTP_METHODS:
            if method in base_item and method not in candidate_item:
                self._add(
                    "operation_removed", BREAKING, path, method, "",
                    f"{method.upper()} {path} was removed",
                )
            elif method in candidate_item and method not in base_item:
                self._add(
                    "operation_added", NON_BREAKING, path, method, "",
                    f"{method.upper()} {path} was added",
                )
            elif method in base_item:
                self._compare_operation(path, method, base_item, candidate_item)

    def _compare_operation(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        def emit(kind: str, severity: str, location: str, message: str) -> None:
            self._add(kind, severity, path, method, location, message)

        base_op = _resolve(self.base, base_item[method])
        candidate_op = _resolve(self.candidate, candidate_item[method])
        self._compare_parameters(
            self._parameters(self.base, base_item, base_op),
            self._parameters(self.candidate, candidate_item, candidate_op),
            emit,
        )
        self._compare_request_body(
            _resolve(self.base, base_op.get("requestBody")),
            _resolve(self.candidate, candidate_op.get("requestBody")),
            emit,
        )
        self._compare_responses(
            base_op.get("responses") or {}, candidate_op.get("responses") or {}, emit
        )

    @staticmethod
    def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        merged = {}
        for raw in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            parameter = _resolve(document, raw)
            merged[(parameter.get("in", ""), parameter.get("name", ""))] = parameter
        return merged

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _compare_parameters(self, base: dict, candidate: dict, emit: _Emit) -> None:
        for key in sorted(candidate):
            where, name = key
            location = f"parameters.{where}.{name}"
            label = f"{where} parameter {name!r}"
            new_required = self._is_required(candidate[key])
            if key not in base:
                if new_required:
                    emit("required_parameter_added", BREAKING, location, f"required {label} was added")
                else:
                    emit("optional_parameter_added", NON_BREAKING, location, f"optional {label} was added")
                continue
            old_required = self._is_required(base[key])
            if new_required and not old_required:
                emit("parameter_became_required", BREAKING, location, f"{label} became required")
            elif old_required and not new_required:
                emit("parameter_became_optional", NON_BREAKING, location, f"{label} became optional")
            self._compare_schema(
                base[key].get("schema"), candidate[key].get("schema"), _REQUEST, location, emit, set()
            )

    def _compare_request_body(self, base: Mapping, candidate: Mapping, emit: _Emit) -> None:
        if candidate.get("required") is True and base.get("required") is not True:
            emit("request_body_became_required", BREAKING, "request.body", "request body became required")
        self._compare_content(
            base.get("content") or {}, candidate.get("content") or {}, _REQUEST, "request.body", emit
        )

    def _compare_responses(self, base: Mapping, candidate: Mapping, emit: _Emit) -> None:
        base = {str(code): response for code, response in base.items()}
        candidate = {str(code): response for code, response in candidate.items()}
        for code in sorted(set(base) | set(candidate)):
            location = f"responses.{code}"
            if code not in candidate:
                emit("response_removed", BREAKING, location, f"response {code} was removed")
            elif code not in base:
                emit("response_added", NON_BREAKING, location, f"response {code} was added")
            else:
                self._compare_content(
                    _resolve(self.base, base[code]).get("content") or {},
                    _resolve(self.candidate, candidate[code]).get("content") or {},
                    _RESPONSE,
                    location,
                    emit,
                )

    def _compare_content(
        self, base: Mapping, candidate: Mapping, direction: str, prefix: str, emit: _Emit
    ) -> None:
        for media_type in sorted(set(base) | set(candidate)):
            location = f"{prefix}.{media_type}"
            if media_type not in candidate:
                emit("media_type_removed", BREAKING, location, f"{direction} media type {media_type} was removed")
            elif media_type not in base:
                emit("media_type_added", NON_BREAKING, location, f"{direction} media type {media_type} was added")
            else:
                self._compare_schema(
                    base[media_type].get("schema"),
                    candidate[media_type].get("schema"),
                    direction,
                    location,
                    emit,
                    set(),
                )

    def _compare_schema(
        self,
        base_raw: object,
        candidate_raw: object,
        direction: str,
        location: str,
        emit: _Emit,
        visited: set[tuple[int, int]],
    ) -> None:
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)
        pair = (id(base), id(candidate))
        if pair in visited:
            return
        visited.add(pair)

        old_type, new_type = base.get("type"), candidate.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            emit("type_changed", BREAKING, location, f"type changed from {old_type} to {new_type}")
            return

        self._compare_enum(base, candidate, direction, location, emit)
        self._compare_properties(base, candidate, direction, location, emit, visited)
        if "items" in base and "items" in candidate:
            self._compare_schema(
                base["items"], candidate["items"], direction, f"{location}[]", emit, visited
            )

    @staticmethod
    def _compare_enum(
        base: Mapping, candidate: Mapping, direction: str, location: str, emit: _Emit
    ) -> None:
        old_values, new_values = _enum_keys(base), _enum_keys(candidate)
        if old_values == new_values:
            return
        # A missing enum accepts every value: adding one narrows, dropping one widens.
        if old_values is None:
            narrowed, widened = "enum constraint added", ""
        elif new_values is None:
            narrowed, widened = "", "enum constraint removed"
        else:
            removed = sorted(set(old_values) - set(new_values))
            added = sorted(set(new_values) - set(old_values))
            narrowed = f"values removed: {', '.join(removed)}" if removed else ""
            widened = f"values added: {', '.join(added)}" if added else ""
        # Requests break when accepted values shrink; responses when new values appear.
        if narrowed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            emit("enum_narrowed", severity, location, f"{direction} enum narrowed ({narrowed})")
        if widened:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            emit("enum_widened", severity, location, f"{direction} enum widened ({widened})")

    def _compare_properties(
        self,
        base: Mapping,
        candidate: Mapping,
        direction: str,
        location: str,
        emit: _Emit,
        visited: set[tuple[int, int]],
    ) -> None:
        old_props = base.get("properties") or {}
        new_props = candidate.get("properties") or {}
        old_required = set(base.get("required") or [])
        new_required = set(candidate.get("required") or [])
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{location}.{name}"
            label = f"{direction} field {name!r}"
            if name not in new_props:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                emit("field_removed", severity, field, f"{label} was removed")
            elif name not in old_props:
                if direction == _REQUEST and name in new_required:
                    emit("required_field_added", BREAKING, field, f"required {label} was added")
                else:
                    emit("optional_field_added", NON_BREAKING, field, f"optional {label} was added")
            else:
                if name in new_required and name not in old_required:
                    severity = BREAKING if direction == _REQUEST else NON_BREAKING
                    emit("field_became_required", severity, field, f"{label} became required")
                elif name in old_required and name not in new_required:
                    severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                    emit("field_became_optional", severity, field, f"{label} became optional")
                self._compare_schema(
                    old_props[name], new_props[name], direction, field, emit, visited
                )


def _sort_key(change: ApiChange) -> tuple:
    method_index = -1 if change.method is None else _METHOD_ORDER.get(change.method, len(HTTP_METHODS))
    return (change.path, method_index, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every detected change."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI mappings")
    comparator = _Comparator(base, candidate)
    comparator.run()
    changes = tuple(sorted(comparator.changes, key=_sort_key))
    return OpenApiDiff(
        changes=changes,
        has_breaking_changes=any(change.is_breaking for change in changes),
    )
