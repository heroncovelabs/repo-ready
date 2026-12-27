"""Compare two OpenAPI 3.x documents and classify each change.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base
and a candidate document and reports one :class:`Change` per difference in

* paths and HTTP methods: removed is breaking, added is not;
* parameters, identified by location (``in``) and name: a new required
  parameter or one that became required is breaking, a new optional or a
  removed parameter is not;
* request bodies, per media type: a body that became required, a new
  required field or an existing field that became required is breaking; a
  new optional field or a removed field is not;
* response status codes: removed is breaking, added is not; and their
  schemas, per media type: a removed property is breaking, an added one is
  not.

Parameter, request and response schemas are compared recursively through
``properties`` and array ``items``, so nested fields are diffed too.  In
every schema a changed ``type`` and a narrowed ``enum`` (values removed, or
an enum introduced) are breaking; a widened ``enum`` is not.  A media type
missing on one side is compared as an empty schema.  Local ``$ref`` pointers
such as ``#/components/schemas/User`` are resolved.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["BREAKING", "HTTP_METHODS", "NON_BREAKING", "Change", "OpenApiDiff", "diff_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"

# A change found inside an operation: (location, kind, severity, detail).
_Finding = tuple[str, str, str, str]


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path changes.
    ``location`` names the changed element, for example
    ``parameter.query.limit``, ``request.application/json.address.city`` or
    ``response.200.application/json.items[].id``; it is empty for path and
    method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    detail: str = ""

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    return OpenApiDiff(tuple(sorted(_Differ(base, candidate).diff())))


def _resolve(doc: Mapping[str, Any], node: Any) -> Any:
    """Follow local ``$ref`` pointers in ``node``; unresolvable ones yield ``{}``."""
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in visited:
            return {}
        visited.add(ref)
        node = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            node = node.get(part) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._base = base
        self._candidate = candidate

    def diff(self) -> Iterator[Change]:
        base_paths = self._base.get("paths") or {}
        cand_paths = self._candidate.get("paths") or {}
        for path in base_paths.keys() - cand_paths.keys():
            yield Change(path, "", "", "path_removed", BREAKING)
        for path in cand_paths.keys() - base_paths.keys():
            yield Change(path, "", "", "path_added", NON_BREAKING)
        for path in base_paths.keys() & cand_paths.keys():
            base_item = _resolve(self._base, base_paths[path])
            cand_item = _resolve(self._candidate, cand_paths[path])
            for method in HTTP_METHODS:
                if method in base_item and method not in cand_item:
                    yield Change(path, method, "", "operation_removed", BREAKING)
                elif method in cand_item and method not in base_item:
                    yield Change(path, method, "", "operation_added", NON_BREAKING)
                elif method in base_item:
                    for finding in self._diff_operation(base_item, cand_item, method):
                        yield Change(path, method, *finding)

    def _diff_operation(
        self, base_item: Mapping[str, Any], cand_item: Mapping[str, Any], method: str
    ) -> Iterator[_Finding]:
        yield from self._diff_parameters(
            self._parameters(self._base, base_item, method),
            self._parameters(self._candidate, cand_item, method),
        )
        base_op = _resolve(self._base, base_item[method])
        cand_op = _resolve(self._candidate, cand_item[method])
        yield from self._diff_request(base_op, cand_op)
        yield from self._diff_responses(base_op, cand_op)

    @staticmethod
    def _parameters(
        doc: Mapping[str, Any], item: Mapping[str, Any], method: str
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        operation = _resolve(doc, item[method])
        params = {}
        for raw in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            param = _resolve(doc, raw)
            if "name" in param and "in" in param:
                params[(str(param["in"]), str(param["name"]))] = param
        return params

    def _diff_parameters(
        self,
        base_params: Mapping[tuple[str, str], Mapping[str, Any]],
        cand_params: Mapping[tuple[str, str], Mapping[str, Any]],
    ) -> Iterator[_Finding]:
        def required(param: Mapping[str, Any]) -> bool:
            return param.get("in") == "path" or param.get("required") is True

        for key in base_params.keys() | cand_params.keys():
            location = f"parameter.{key[0]}.{key[1]}"
            if key not in cand_params:
                yield location, "parameter_removed", NON_BREAKING, ""
            elif key not in base_params:
                if required(cand_params[key]):
                    yield location, "required_parameter_added", BREAKING, ""
                else:
                    yield location, "optional_parameter_added", NON_BREAKING, ""
            else:
                if required(cand_params[key]) and not required(base_params[key]):
                    yield location, "parameter_became_required", BREAKING, ""
                yield from self._diff_schema(
                    base_params[key].get("schema"),
                    cand_params[key].get("schema"),
                    location,
                    _REQUEST,
                    frozenset(),
                )

    def _diff_request(
        self, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> Iterator[_Finding]:
        base_body = _resolve(self._base, base_op.get("requestBody"))
        cand_body = _resolve(self._candidate, cand_op.get("requestBody"))
        if cand_body.get("required") is True and base_body.get("required") is not True:
            yield _REQUEST, "request_body_became_required", BREAKING, ""
        yield from self._diff_content(base_body, cand_body, _REQUEST, _REQUEST)

    def _diff_responses(
        self, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> Iterator[_Finding]:
        base_responses = {str(code): r for code, r in (base_op.get("responses") or {}).items()}
        cand_responses = {str(code): r for code, r in (cand_op.get("responses") or {}).items()}
        for code in base_responses.keys() | cand_responses.keys():
            location = f"{_RESPONSE}.{code}"
            if code not in cand_responses:
                yield location, "response_status_removed", BREAKING, ""
            elif code not in base_responses:
                yield location, "response_status_added", NON_BREAKING, ""
            else:
                yield from self._diff_content(
                    _resolve(self._base, base_responses[code]),
                    _resolve(self._candidate, cand_responses[code]),
                    location,
                    _RESPONSE,
                )

    def _diff_content(
        self,
        base_holder: Mapping[str, Any],
        cand_holder: Mapping[str, Any],
        location: str,
        direction: str,
    ) -> Iterator[_Finding]:
        """Diff the schemas of a request body's or response's media types."""
        base_content = base_holder.get("content") or {}
        cand_content = cand_holder.get("content") or {}
        for media_type in base_content.keys() | cand_content.keys():
            yield from self._diff_schema(
                (base_content.get(media_type) or {}).get("schema"),
                (cand_content.get(media_type) or {}).get("schema"),
                f"{location}.{media_type}",
                direction,
                frozenset(),
            )

    def _diff_schema(
        self,
        base_raw: Any,
        cand_raw: Any,
        location: str,
        direction: str,
        seen: frozenset[tuple[int, int]],
    ) -> Iterator[_Finding]:
        base = _resolve(self._base, base_raw)
        cand = _resolve(self._candidate, cand_raw)
        pair = (id(base), id(cand))
        if pair in seen:
            return
        seen = seen | {pair}

        if "type" in base and "type" in cand and base["type"] != cand["type"]:
            yield location, "type_changed", BREAKING, f"{base['type']!r} -> {cand['type']!r}"
        yield from self._diff_enum(base, cand, location)

        base_props = base.get("properties") or {}
        cand_props = cand.get("properties") or {}
        base_required = set(base.get("required") or ())
        cand_required = set(cand.get("required") or ())
        for name in base_props.keys() | cand_props.keys():
            field = f"{location}.{name}"
            if name not in cand_props:
                if direction == _RESPONSE:
                    yield field, "response_property_removed", BREAKING, ""
                else:
                    yield field, "request_field_removed", NON_BREAKING, ""
            elif name not in base_props:
                if direction == _RESPONSE:
                    yield field, "response_property_added", NON_BREAKING, ""
                elif name in cand_required:
                    yield field, "required_request_field_added", BREAKING, ""
                else:
                    yield field, "optional_request_field_added", NON_BREAKING, ""
            else:
                if direction == _REQUEST and name in cand_required - base_required:
                    yield field, "request_field_became_required", BREAKING, ""
                yield from self._diff_schema(
                    base_props[name], cand_props[name], field, direction, seen
                )

        if "items" in base or "items" in cand:
            yield from self._diff_schema(
                base.get("items"), cand.get("items"), f"{location}[]", direction, seen
            )

    @staticmethod
    def _diff_enum(
        base: Mapping[str, Any], cand: Mapping[str, Any], location: str
    ) -> Iterator[_Finding]:
        if "enum" not in cand:
            if "enum" in base:
                yield location, "enum_removed", NON_BREAKING, ""
            return
        if "enum" not in base:
            yield location, "enum_added", BREAKING, ""
            return
        removed = [value for value in base["enum"] if value not in cand["enum"]]
        added = [value for value in cand["enum"] if value not in base["enum"]]
        if removed:
            yield location, "enum_narrowed", BREAKING, f"removed {sorted(removed, key=repr)!r}"
        if added:
            yield location, "enum_widened", NON_BREAKING, f"added {sorted(added, key=repr)!r}"
