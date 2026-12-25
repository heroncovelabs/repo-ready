"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents (``dict`` objects, e.g. from :func:`json.loads`):

* ``paths`` and their HTTP methods: removing either is breaking, adding is not.
* operation parameters, keyed by ``in`` and ``name`` (path-level parameters
  overridden by the operation's own): a new required parameter, an optional
  one becoming required and a removed parameter are breaking; a new optional
  parameter is not.  Path parameters are always required.
* ``requestBody`` and response ``content`` schemas per media type, recursing
  into ``properties`` and array ``items``.
* response status codes: removing one is breaking, adding one is not.

Schema changes are judged by the direction data flows.  In requests (bodies
and parameter schemas) a new required field, a field becoming required and a
narrowed ``enum`` break clients; additive optional fields do not.  In
responses a removed property, a property becoming optional and a widened
``enum`` break clients; added properties do not.  A changed ``type`` is
always breaking.

Local ``$ref`` pointers (``#/components/...``) are resolved against their own
document; recursive schemas are visited once per pair of references.

Changes are sorted by path, method in :data:`HTTP_METHODS` order (path-level
changes first), location, then kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` is a dotted
    pointer within the operation, such as ``parameters.query.limit``,
    ``requestBody.application/json.address.city`` or
    ``responses.200.application/json.items[].id``; it is empty for path and
    operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes and the gate verdict: ``True`` if any change breaks."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Return the changes from ``base`` to ``candidate`` and the gate verdict."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("OpenAPI documents must be mappings")
    changes = sorted(_Differ(base, candidate).run(), key=_sort_key)
    return OpenApiDiff(
        changes=tuple(changes),
        has_breaking_changes=any(change.breaking for change in changes),
    )


def _sort_key(change: ApiChange) -> tuple[str, int, str, str]:
    method_rank = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_rank, change.location, change.kind)


def _mapping(value: Any) -> dict[str, Any]:
    """Return ``value`` with string keys, or an empty dict if not a mapping."""
    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items()}


def _ref_of(node: Any) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    return {name for name in required if isinstance(name, str)} if isinstance(required, list) else set()


def _format_values(values: list[Any]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._base = base
        self._candidate = candidate
        self._changes: list[ApiChange] = []

    def run(self) -> list[ApiChange]:
        base_paths = _mapping(self._base.get("paths"))
        cand_paths = _mapping(self._candidate.get("paths"))
        for path in sorted(base_paths.keys() | cand_paths.keys()):
            if path not in cand_paths:
                self._add((path, None), "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self._add((path, None), "", "path_added", False, f"path {path} was added")
            else:
                self._diff_path_item(path, base_paths[path], cand_paths[path])
        return self._changes

    def _add(
        self,
        where: tuple[str, str | None],
        location: str,
        kind: str,
        breaking: bool,
        detail: str,
    ) -> None:
        path, method = where
        self._changes.append(ApiChange(path, method, location, kind, breaking, detail))

    def _resolve(self, doc: Mapping[str, Any], node: Any) -> Any:
        """Follow local ``$ref`` pointers; unresolvable or cyclic refs give ``{}``."""
        seen: set[str] = set()
        while (ref := _ref_of(node)) is not None:
            if ref in seen or not ref.startswith("#/"):
                return {}
            seen.add(ref)
            node = doc
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    return {}
                node = node[token]
        return node

    def _diff_path_item(self, path: str, base_item: Any, cand_item: Any) -> None:
        base_item = _mapping(self._resolve(self._base, base_item))
        cand_item = _mapping(self._resolve(self._candidate, cand_item))
        for method in HTTP_METHODS:
            base_op, cand_op = base_item.get(method), cand_item.get(method)
            where = (path, method)
            if base_op is None and cand_op is None:
                continue
            if cand_op is None:
                self._add(where, "", "operation_removed", True, f"{method.upper()} {path} was removed")
            elif base_op is None:
                self._add(where, "", "operation_added", False, f"{method.upper()} {path} was added")
            else:
                self._diff_parameters(
                    where,
                    self._parameters(self._base, base_item.get("parameters"), base_op),
                    self._parameters(self._candidate, cand_item.get("parameters"), cand_op),
                )
                self._diff_request_body(where, base_op.get("requestBody"), cand_op.get("requestBody"))
                self._diff_responses(where, base_op.get("responses"), cand_op.get("responses"))

    def _parameters(
        self, doc: Mapping[str, Any], path_level: Any, operation: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        params: dict[tuple[str, str], Mapping[str, Any]] = {}
        for level in (path_level, operation.get("parameters")):
            for raw in level if isinstance(level, list) else ():
                param = self._resolve(doc, raw)
                if isinstance(param, Mapping) and "name" in param and "in" in param:
                    params[(str(param["in"]), str(param["name"]))] = param
        return params

    def _diff_parameters(
        self,
        where: tuple[str, str | None],
        base_params: dict[tuple[str, str], Mapping[str, Any]],
        cand_params: dict[tuple[str, str], Mapping[str, Any]],
    ) -> None:
        for key in sorted(base_params.keys() | cand_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in cand_params:
                self._add(where, location, "parameter_removed", True, f"{label} was removed")
                continue
            now_required = _is_required(cand_params[key])
            if key not in base_params:
                if now_required:
                    self._add(where, location, "required_parameter_added", True, f"required {label} was added")
                else:
                    self._add(where, location, "optional_parameter_added", False, f"optional {label} was added")
                continue
            was_required = _is_required(base_params[key])
            if now_required and not was_required:
                self._add(where, location, "parameter_became_required", True, f"{label} became required")
            elif was_required and not now_required:
                self._add(where, location, "parameter_became_optional", False, f"{label} became optional")
            self._diff_schema(
                where, location, _REQUEST, base_params[key].get("schema"), cand_params[key].get("schema")
            )

    def _diff_request_body(self, where: tuple[str, str | None], base_body: Any, cand_body: Any) -> None:
        base_body = self._resolve(self._base, base_body)
        cand_body = self._resolve(self._candidate, cand_body)
        location = "requestBody"
        if not isinstance(base_body, Mapping) and not isinstance(cand_body, Mapping):
            return
        if not isinstance(cand_body, Mapping):
            self._add(where, location, "request_body_removed", True, "request body was removed")
            return
        now_required = cand_body.get("required") is True
        if not isinstance(base_body, Mapping):
            state = "required" if now_required else "optional"
            self._add(where, location, "request_body_added", now_required, f"{state} request body was added")
            return
        if now_required and base_body.get("required") is not True:
            self._add(where, location, "request_body_became_required", True, "request body became required")
        self._diff_content(where, location, _REQUEST, base_body.get("content"), cand_body.get("content"))

    def _diff_responses(self, where: tuple[str, str | None], base_responses: Any, cand_responses: Any) -> None:
        base_responses = _mapping(base_responses)
        cand_responses = _mapping(cand_responses)
        for status in sorted(base_responses.keys() | cand_responses.keys()):
            location = f"responses.{status}"
            if status not in cand_responses:
                self._add(where, location, "response_removed", True, f"response {status} was removed")
            elif status not in base_responses:
                self._add(where, location, "response_added", False, f"response {status} was added")
            else:
                base_response = _mapping(self._resolve(self._base, base_responses[status]))
                cand_response = _mapping(self._resolve(self._candidate, cand_responses[status]))
                self._diff_content(
                    where, location, _RESPONSE, base_response.get("content"), cand_response.get("content")
                )

    def _diff_content(
        self, where: tuple[str, str | None], prefix: str, direction: str, base_content: Any, cand_content: Any
    ) -> None:
        base_content = _mapping(base_content)
        cand_content = _mapping(cand_content)
        for media in sorted(base_content.keys() | cand_content.keys()):
            location = f"{prefix}.{media}"
            if media not in cand_content:
                self._add(where, location, "media_type_removed", True, f"{direction} media type {media} was removed")
            elif media not in base_content:
                self._add(where, location, "media_type_added", False, f"{direction} media type {media} was added")
            else:
                self._diff_schema(
                    where,
                    location,
                    direction,
                    _mapping(base_content[media]).get("schema"),
                    _mapping(cand_content[media]).get("schema"),
                )

    def _diff_schema(
        self,
        where: tuple[str, str | None],
        location: str,
        direction: str,
        base: Any,
        cand: Any,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref_of(base), _ref_of(cand))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        base = self._resolve(self._base, base)
        cand = self._resolve(self._candidate, cand)
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        request = direction == _REQUEST

        if base.get("type") != cand.get("type"):
            self._add(
                where, location, "type_changed", True, f"type changed from {base.get('type')!r} to {cand.get('type')!r}"
            )
            return

        self._diff_enum(where, location, request, base.get("enum"), cand.get("enum"))

        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = _required_names(base)
        cand_required = _required_names(cand)
        for name in sorted(base_props.keys() | cand_props.keys()):
            field = f"{location}.{name}"
            if name not in cand_props:
                self._add(where, field, "property_removed", not request, f"{direction} property {name!r} was removed")
            elif name not in base_props:
                if request and name in cand_required:
                    self._add(where, field, "required_property_added", True, f"required request property {name!r} was added")
                else:
                    self._add(where, field, "property_added", False, f"optional {direction} property {name!r} was added")
            else:
                if name in cand_required and name not in base_required:
                    self._add(where, field, "property_became_required", request, f"{direction} property {name!r} became required")
                elif name in base_required and name not in cand_required:
                    self._add(where, field, "property_became_optional", not request, f"{direction} property {name!r} became optional")
                self._diff_schema(where, field, direction, base_props[name], cand_props[name], seen)

        if "items" in base or "items" in cand:
            self._diff_schema(where, f"{location}[]", direction, base.get("items"), cand.get("items"), seen)

    def _diff_enum(
        self, where: tuple[str, str | None], location: str, request: bool, base_enum: Any, cand_enum: Any
    ) -> None:
        """A missing ``enum`` allows any value; narrowing breaks requests, widening breaks responses."""
        if isinstance(base_enum, list) and isinstance(cand_enum, list):
            removed = [value for value in base_enum if value not in cand_enum]
            added = [value for value in cand_enum if value not in base_enum]
            if removed:
                self._add(where, location, "enum_narrowed", request, f"enum values removed: {_format_values(removed)}")
            if added:
                self._add(where, location, "enum_widened", not request, f"enum values added: {_format_values(added)}")
        elif isinstance(cand_enum, list):
            self._add(where, location, "enum_narrowed", request, f"values restricted to: {_format_values(cand_enum)}")
        elif isinstance(base_enum, list):
            self._add(where, location, "enum_widened", not request, "enum restriction was removed")


def _is_required(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or param.get("required") is True
