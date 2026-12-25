"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ChangeRecord` per change plus a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (an *endpoint* is a path plus a method);
* operation ``parameters`` (merged with path-level ones), keyed by ``in`` and
  ``name``, including their ``required`` flag and ``schema``;
* the ``requestBody`` and its per-media-type ``schema``;
* ``responses`` status codes and their per-media-type ``schema``.

Schemas are compared on ``type``, ``enum``, ``properties``, ``required`` and
``items``, recursing into kept properties and array items.  Local ``$ref``
pointers (``#/components/...``) are resolved in their own document; a
reference that is already being compared higher up is not entered again.

A change is *breaking* when a client written against the base document may
stop working against the candidate.  Removed endpoints, response status codes
and media types, newly required parameters, request bodies and request fields,
removed or no-longer-required response properties, narrowed enums and changed
types are breaking.  Additions of optional inputs, of outputs, and removals of
inputs are not.

Records are sorted by path, method, location, kind, breaking and detail, so the report
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised inside an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping[str, Any] = {}


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``location`` is a slash-separated position inside the operation, such as
    ``parameters/query/limit`` or ``requestBody/application/json/properties/name``.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes found, sorted, with the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted change report."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents parsed into mappings")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiffReport(changes=tuple(sorted(differ.changes)))


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else _EMPTY


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _resolve(document: Mapping[str, Any], node: Any) -> tuple[Mapping[str, Any], str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref followed."""
    node = _mapping(node)
    last_ref = None
    seen: set[str] = set()
    while isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/"):
        ref = node["$ref"]
        if ref in seen:
            return _EMPTY, ref
        seen.add(ref)
        last_ref = ref
        target: Any = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = _mapping(target).get(part)
        node = _mapping(target)
    return node, last_ref


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._base = base
        self._candidate = candidate
        self.changes: list[ChangeRecord] = []

    def _record(
        self, scope: tuple[str, str], location: str, kind: str, breaking: bool, detail: str
    ) -> None:
        path, method = scope
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, detail))

    def diff_paths(self) -> None:
        old_paths = _mapping(self._base.get("paths"))
        new_paths = _mapping(self._candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = _mapping(old_paths.get(path))
            new_item = _mapping(new_paths.get(path))
            for method in HTTP_METHODS:
                old_op, new_op = old_item.get(method), new_item.get(method)
                scope = (path, method.upper())
                if isinstance(old_op, Mapping) and not isinstance(new_op, Mapping):
                    self._record(scope, "", "endpoint_removed", True, "endpoint removed")
                elif isinstance(new_op, Mapping) and not isinstance(old_op, Mapping):
                    self._record(scope, "", "endpoint_added", False, "endpoint added")
                elif isinstance(old_op, Mapping) and isinstance(new_op, Mapping):
                    self._diff_parameters(scope, old_item, old_op, new_item, new_op)
                    self._diff_request_body(scope, old_op, new_op)
                    self._diff_responses(scope, old_op, new_op)

    def _parameters(
        self, document: Mapping[str, Any], item: Mapping[str, Any], operation: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        params: dict[tuple[str, str], Mapping[str, Any]] = {}
        for source in (item, operation):
            raw_params = source.get("parameters")
            for raw in raw_params if isinstance(raw_params, list) else []:
                param, _ = _resolve(document, raw)
                name, where = param.get("name"), param.get("in")
                if isinstance(name, str) and isinstance(where, str):
                    params[(where, name)] = param
        return params

    def _diff_parameters(
        self,
        scope: tuple[str, str],
        old_item: Mapping[str, Any],
        old_op: Mapping[str, Any],
        new_item: Mapping[str, Any],
        new_op: Mapping[str, Any],
    ) -> None:
        old_params = self._parameters(self._base, old_item, old_op)
        new_params = self._parameters(self._candidate, new_item, new_op)
        for key in sorted(old_params.keys() | new_params.keys()):
            where, name = key
            location = f"parameters/{where}/{name}"
            if key not in new_params:
                self._record(scope, location, "parameter_removed", False, "parameter removed")
                continue
            new_required = bool(new_params[key].get("required"))
            if key not in old_params:
                detail = "added required parameter" if new_required else "added optional parameter"
                self._record(scope, location, "parameter_added", new_required, detail)
                continue
            old_required = bool(old_params[key].get("required"))
            if new_required and not old_required:
                self._record(
                    scope, location, "parameter_required", True, "parameter became required"
                )
            elif old_required and not new_required:
                self._record(
                    scope, location, "parameter_optional", False, "parameter became optional"
                )
            self._diff_schema(
                scope,
                f"{location}/schema",
                old_params[key].get("schema"),
                new_params[key].get("schema"),
                request=True,
                visiting=frozenset(),
            )

    def _diff_request_body(
        self, scope: tuple[str, str], old_op: Mapping[str, Any], new_op: Mapping[str, Any]
    ) -> None:
        location = "requestBody"
        has_old, has_new = "requestBody" in old_op, "requestBody" in new_op
        old_body, _ = _resolve(self._base, old_op.get("requestBody"))
        new_body, _ = _resolve(self._candidate, new_op.get("requestBody"))
        new_required = bool(new_body.get("required"))
        if has_old and not has_new:
            self._record(scope, location, "request_body_removed", False, "request body removed")
        elif has_new and not has_old:
            detail = "added required request body" if new_required else "added optional request body"
            self._record(scope, location, "request_body_added", new_required, detail)
        elif has_old and has_new:
            if new_required and not old_body.get("required"):
                self._record(
                    scope, location, "request_body_required", True, "request body became required"
                )
            self._diff_content(scope, location, old_body, new_body, request=True)

    def _diff_responses(
        self, scope: tuple[str, str], old_op: Mapping[str, Any], new_op: Mapping[str, Any]
    ) -> None:
        old_responses = {str(code): body for code, body in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): body for code, body in _mapping(new_op.get("responses")).items()}
        for code in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses/{code}"
            if code not in new_responses:
                self._record(scope, location, "response_removed", True, f"status {code} removed")
            elif code not in old_responses:
                self._record(scope, location, "response_added", False, f"status {code} added")
            else:
                old_response, _ = _resolve(self._base, old_responses[code])
                new_response, _ = _resolve(self._candidate, new_responses[code])
                self._diff_content(scope, location, old_response, new_response, request=False)

    def _diff_content(
        self,
        scope: tuple[str, str],
        location: str,
        old_holder: Mapping[str, Any],
        new_holder: Mapping[str, Any],
        *,
        request: bool,
    ) -> None:
        old_content = _mapping(old_holder.get("content"))
        new_content = _mapping(new_holder.get("content"))
        for media in sorted(old_content.keys() | new_content.keys()):
            media_location = f"{location}/{media}"
            if media not in new_content:
                self._record(
                    scope, media_location, "media_type_removed", True, f"{media} removed"
                )
            elif media not in old_content:
                self._record(scope, media_location, "media_type_added", False, f"{media} added")
            else:
                self._diff_schema(
                    scope,
                    media_location,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    request=request,
                    visiting=frozenset(),
                )

    def _diff_schema(
        self,
        scope: tuple[str, str],
        location: str,
        old_raw: Any,
        new_raw: Any,
        *,
        request: bool,
        visiting: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _resolve(self._base, old_raw)
        new, new_ref = _resolve(self._candidate, new_raw)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._record(
                scope, location, "type_changed", True, f"type {old_type!r} -> {new_type!r}"
            )

        self._diff_enum(scope, location, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required, new_required = _required_names(old), _required_names(new)
        for name in sorted(old_props.keys() | new_props.keys()):
            prop_location = f"{location}/properties/{name}"
            if name not in new_props:
                self._record(
                    scope, prop_location, "property_removed", not request, "property removed"
                )
            elif name not in old_props:
                required = name in new_required
                detail = "added required property" if required else "added optional property"
                self._record(
                    scope, prop_location, "property_added", request and required, detail
                )
            else:
                if name in new_required and name not in old_required:
                    self._record(
                        scope, prop_location, "required_added", request, "property became required"
                    )
                elif name in old_required and name not in new_required:
                    self._record(
                        scope,
                        prop_location,
                        "required_removed",
                        not request,
                        "property became optional",
                    )
                self._diff_schema(
                    scope,
                    prop_location,
                    old_props[name],
                    new_props[name],
                    request=request,
                    visiting=visiting,
                )

        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self._diff_schema(
                scope,
                f"{location}/items",
                old["items"],
                new["items"],
                request=request,
                visiting=visiting,
            )

    def _diff_enum(self, scope: tuple[str, str], location: str, old_enum: Any, new_enum: Any) -> None:
        old_values = old_enum if isinstance(old_enum, list) else None
        new_values = new_enum if isinstance(new_enum, list) else None
        if old_values is None and new_values is not None:
            self._record(scope, location, "enum_narrowed", True, f"enum introduced {new_values!r}")
        elif old_values is not None and new_values is None:
            self._record(scope, location, "enum_widened", False, "enum dropped")
        elif old_values is not None and new_values is not None:
            removed = [value for value in old_values if value not in new_values]
            added = [value for value in new_values if value not in old_values]
            if removed:
                self._record(scope, location, "enum_narrowed", True, f"removed values {removed!r}")
            if added:
                self._record(scope, location, "enum_widened", False, f"added values {added!r}")
