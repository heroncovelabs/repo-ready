"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the ``base``
and ``candidate`` documents and returns an :class:`OpenApiDiff` holding one
:class:`OpenApiChange` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

The compared subset is:

* endpoints: each HTTP method under each entry of ``paths``;
* parameters: path-level parameters overridden by the operation's own,
  identified by location (``in``) and name; path parameters are always
  required;
* request bodies: ``required`` and the schema of each media type;
* responses: status codes and the schema of each media type.

Schemas are compared recursively through ``properties`` and ``items``,
checking ``type``, ``enum`` and ``required``.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved; recursive schemas are compared
once per pair of referenced definitions.

Whether a change breaks clients depends on the direction data flows.  In a
request (parameters and request bodies) removing enum values, adding a
required field and making a field required break clients, while adding an
optional field does not.  In a response removing a property or adding enum
values breaks clients, while adding a property does not.  Removing an
endpoint, a status code or a media type, and changing a schema ``type`` are
always breaking.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location, kind and detail, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``location`` names the changed element within the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for
    endpoint-level changes.  ``severity`` is :data:`BREAKING` or
    :data:`NON_BREAKING`.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from ``base`` to ``candidate``, sorted deterministically."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents as mappings")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))


def _sort_key(change: OpenApiChange) -> tuple:
    method_rank = _METHOD_ORDER.get(change.method, len(HTTP_METHODS))
    return (change.path, method_rank, change.method, change.location, change.kind, change.detail)


def _deref(doc: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` chains from ``node``; return the target and last pointer."""
    refs: list[str] = []
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in refs:
            break
        refs.append(ref)
        target: object = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = target.get(part) if isinstance(target, Mapping) else None
        node = target
    return (node if isinstance(node, Mapping) else {}), (refs[-1] if refs else None)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, detail: str) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(OpenApiChange(path, method, location, kind, severity, detail))

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            base_item = _deref(self.base, base_paths.get(path))[0]
            cand_item = _deref(self.candidate, cand_paths.get(path))[0]
            for method in HTTP_METHODS:
                in_base, in_cand = method in base_item, method in cand_item
                if in_base and not in_cand:
                    self.add(path, method, "", "endpoint_removed", True, "operation no longer exists")
                elif in_cand and not in_base:
                    self.add(path, method, "", "endpoint_added", False, "new operation")
                elif in_base:
                    self.diff_operation(path, method, base_item, cand_item)

    def diff_operation(self, path: str, method: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_op = _mapping(base_item[method])
        cand_op = _mapping(cand_item[method])
        self.diff_parameters(path, method, base_item, base_op, cand_item, cand_op)
        self.diff_request_body(path, method, base_op, cand_op)
        self.diff_responses(path, method, base_op, cand_op)

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        base_params = _parameters(self.base, base_item, base_op)
        cand_params = _parameters(self.candidate, cand_item, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location = f"parameters.{key[0]}.{key[1]}"
            if key not in cand_params:
                self.add(path, method, location, "parameter_removed", False, "parameter no longer accepted")
                continue
            cand_required = _parameter_required(cand_params[key])
            if key not in base_params:
                if cand_required:
                    self.add(path, method, location, "required_parameter_added", True, "new required parameter")
                else:
                    self.add(path, method, location, "optional_parameter_added", False, "new optional parameter")
                continue
            base_required = _parameter_required(base_params[key])
            if cand_required and not base_required:
                self.add(path, method, location, "parameter_became_required", True, "optional -> required")
            elif base_required and not cand_required:
                self.add(path, method, location, "parameter_became_optional", False, "required -> optional")
            self.diff_schema(
                path,
                method,
                location,
                base_params[key].get("schema"),
                cand_params[key].get("schema"),
                _REQUEST,
                frozenset(),
            )

    def diff_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        in_base, in_cand = "requestBody" in base_op, "requestBody" in cand_op
        if not in_base and not in_cand:
            return
        location = "requestBody"
        base_body = _deref(self.base, base_op.get("requestBody"))[0]
        cand_body = _deref(self.candidate, cand_op.get("requestBody"))[0]
        cand_required = cand_body.get("required") is True
        if not in_cand:
            self.add(path, method, location, "request_body_removed", False, "request body no longer accepted")
            return
        if not in_base:
            if cand_required:
                self.add(path, method, location, "required_request_body_added", True, "new required body")
            else:
                self.add(path, method, location, "optional_request_body_added", False, "new optional body")
            return
        if cand_required and base_body.get("required") is not True:
            self.add(path, method, location, "request_body_became_required", True, "optional -> required")
        self.diff_content(path, method, location, base_body, cand_body, _REQUEST)

    def diff_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = {str(code): value for code, value in _mapping(base_op.get("responses")).items()}
        cand_responses = {str(code): value for code, value in _mapping(cand_op.get("responses")).items()}
        for status in sorted(set(base_responses) | set(cand_responses)):
            location = f"responses.{status}"
            if status not in cand_responses:
                self.add(path, method, location, "response_removed", True, "status code no longer returned")
            elif status not in base_responses:
                self.add(path, method, location, "response_added", False, "new status code")
            else:
                base_response = _deref(self.base, base_responses[status])[0]
                cand_response = _deref(self.candidate, cand_responses[status])[0]
                self.diff_content(path, method, location, base_response, cand_response, _RESPONSE)

    def diff_content(
        self, path: str, method: str, location: str, base: Mapping, cand: Mapping, direction: str
    ) -> None:
        base_content = _mapping(base.get("content"))
        cand_content = _mapping(cand.get("content"))
        for media in sorted(set(base_content) | set(cand_content)):
            media_location = _join(location, media)
            if media not in cand_content:
                self.add(path, method, media_location, f"{direction}_media_type_removed", True, "media type dropped")
            elif media not in base_content:
                self.add(path, method, media_location, f"{direction}_media_type_added", False, "new media type")
            else:
                self.diff_schema(
                    path,
                    method,
                    media_location,
                    _mapping(base_content[media]).get("schema"),
                    _mapping(cand_content[media]).get("schema"),
                    direction,
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: object,
        cand_schema: object,
        direction: str,
        seen: frozenset,
    ) -> None:
        base, base_ref = _deref(self.base, base_schema)
        cand, cand_ref = _deref(self.candidate, cand_schema)
        if base_ref or cand_ref:
            if (base_ref, cand_ref) in seen:
                return
            seen = seen | {(base_ref, cand_ref)}

        if base.get("type") != cand.get("type"):
            detail = f"{base.get('type')!r} -> {cand.get('type')!r}"
            self.add(path, method, location, "type_changed", True, detail)
            return

        self.diff_enum(path, method, location, base, cand, direction)
        self.diff_properties(path, method, location, base, cand, direction, seen)
        if "items" in base and "items" in cand:
            self.diff_schema(
                path, method, f"{location}[]", base["items"], cand["items"], direction, seen
            )

    def diff_enum(
        self, path: str, method: str, location: str, base: Mapping, cand: Mapping, direction: str
    ) -> None:
        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        request = direction == _REQUEST
        if base_enum is None and cand_enum is None:
            return
        if cand_enum is None:
            self.add(path, method, location, "enum_widened", not request, "enum constraint removed")
            return
        if base_enum is None:
            self.add(path, method, location, "enum_narrowed", request, "enum constraint added")
            return
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            detail = "removed " + ", ".join(repr(value) for value in removed)
            self.add(path, method, location, "enum_narrowed", request, detail)
        if added:
            detail = "added " + ", ".join(repr(value) for value in added)
            self.add(path, method, location, "enum_widened", not request, detail)

    def diff_properties(
        self,
        path: str,
        method: str,
        location: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
        seen: frozenset,
    ) -> None:
        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = set(base.get("required") or ())
        cand_required = set(cand.get("required") or ())
        request = direction == _REQUEST
        for name in sorted(set(base_props) | set(cand_props)):
            prop_location = _join(location, name)
            if name not in cand_props:
                kind = f"{direction}_property_removed"
                self.add(path, method, prop_location, kind, not request, "property removed")
            elif name not in base_props:
                if request and name in cand_required:
                    self.add(path, method, prop_location, "required_request_property_added", True, "new required field")
                else:
                    kind = f"{direction}_property_added"
                    self.add(path, method, prop_location, kind, False, "new optional field" if request else "new property")
            else:
                if request and name in cand_required and name not in base_required:
                    self.add(path, method, prop_location, "request_property_became_required", True, "optional -> required")
                self.diff_schema(
                    path, method, prop_location, base_props[name], cand_props[name], direction, seen
                )


def _parameters(doc: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    params: dict[tuple[str, str], Mapping] = {}
    for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
        param = _deref(doc, raw)[0]
        name, location = param.get("name"), param.get("in")
        if isinstance(name, str) and isinstance(location, str):
            params[(location, name)] = param
    return params


def _parameter_required(param: Mapping) -> bool:
    return param.get("in") == "path" or param.get("required") is True
