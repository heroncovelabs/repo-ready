"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base and
a candidate document (mappings, as returned by :func:`json.loads`) and returns
an :class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` gate verdict.

The subset compared is:

* paths and HTTP methods: removals are breaking, additions are not;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, an optional parameter becoming
  required, and a removed parameter are breaking; a new optional parameter is
  not.  Path parameters are always required;
* request bodies: a new required body, a body becoming required, and a
  removed body or media type are breaking;
* response status codes and media types: removals are breaking, additions are
  not;
* schemas, recursively through ``properties`` and array ``items``.

Schema changes depend on the direction data flows.  In requests (bodies and
parameters) a new required property, a property becoming required, and a
narrowed enum are breaking, while a new optional property is not.  In
responses a removed property, a property becoming optional, and a widened
enum are breaking, while a new property is not.  Removed properties and
changed types are breaking in both directions.

Local ``$ref`` pointers (``#/components/...``) are resolved against the
document they appear in; recursive schemas are compared once per cycle.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_BASE, _CANDIDATE = 0, 1
_REQUEST, _RESPONSE = "request", "response"


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` points inside the operation, for example
    ``requestBody.content[application/json].user.name`` or
    ``responses[200].content[application/json].items[]``; it is ``""`` for
    path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes between two documents."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """``True`` when any change is breaking; use it as the gate verdict."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Return the changes that turn ``base`` into ``candidate``."""
    return _Differ(base, candidate).run()


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _ref(node: Any) -> str | None:
    ref = node.get("$ref") if isinstance(node, Mapping) else None
    return ref if isinstance(ref, str) else None


def _is_required_parameter(parameter: Mapping[str, Any]) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _format_values(values: list[Any]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._docs = (base, candidate)
        self._changes: list[ApiChange] = []

    def run(self) -> OpenApiDiff:
        base_paths = _mapping(self._docs[_BASE].get("paths"))
        cand_paths = _mapping(self._docs[_CANDIDATE].get("paths"))
        for path in sorted(base_paths.keys() | cand_paths.keys()):
            if path not in cand_paths:
                self._emit((path, ""), "", "path_removed", True, "path removed")
            elif path not in base_paths:
                self._emit((path, ""), "", "path_added", False, "path added")
            else:
                self._diff_path_item(
                    path,
                    self._resolve(_BASE, base_paths[path]),
                    self._resolve(_CANDIDATE, cand_paths[path]),
                )
        return OpenApiDiff(tuple(sorted(self._changes)))

    def _emit(
        self,
        endpoint: tuple[str, str],
        location: str,
        kind: str,
        breaking: bool,
        detail: str,
    ) -> None:
        path, method = endpoint
        self._changes.append(ApiChange(path, method, location, kind, breaking, detail))

    def _resolve(self, side: int, node: Any) -> Mapping[str, Any]:
        """Follow local ``$ref`` pointers in the document for ``side``."""
        seen: set[str] = set()
        while (ref := _ref(node)) is not None:
            if ref in seen or not ref.startswith("#/"):
                return {}
            seen.add(ref)
            node = self._docs[side]
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                node = node.get(token) if isinstance(node, Mapping) else None
        return _mapping(node)

    def _diff_path_item(
        self, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]
    ) -> None:
        for method in HTTP_METHODS:
            endpoint = (path, method)
            if method in base_item and method not in cand_item:
                self._emit(endpoint, "", "operation_removed", True, "operation removed")
            elif method in cand_item and method not in base_item:
                self._emit(endpoint, "", "operation_added", False, "operation added")
            elif method in base_item:
                base_op, cand_op = _mapping(base_item[method]), _mapping(cand_item[method])
                self._diff_parameters(
                    endpoint,
                    self._parameters(_BASE, base_item, base_op),
                    self._parameters(_CANDIDATE, cand_item, cand_op),
                )
                self._diff_request_body(
                    endpoint, base_op.get("requestBody"), cand_op.get("requestBody")
                )
                self._diff_responses(
                    endpoint,
                    _mapping(base_op.get("responses")),
                    _mapping(cand_op.get("responses")),
                )

    def _parameters(
        self, side: int, item: Mapping[str, Any], operation: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        parameters: dict[tuple[str, str], Mapping[str, Any]] = {}
        for raw in [*_list(item.get("parameters")), *_list(operation.get("parameters"))]:
            parameter = self._resolve(side, raw)
            if isinstance(parameter.get("in"), str) and isinstance(parameter.get("name"), str):
                parameters[(parameter["in"], parameter["name"])] = parameter
        return parameters

    def _diff_parameters(
        self,
        endpoint: tuple[str, str],
        base_params: dict[tuple[str, str], Mapping[str, Any]],
        cand_params: dict[tuple[str, str], Mapping[str, Any]],
    ) -> None:
        for key in sorted(base_params.keys() | cand_params.keys()):
            location = f"parameters[{key[0]}:{key[1]}]"
            old, new = base_params.get(key), cand_params.get(key)
            if new is None:
                self._emit(endpoint, location, "parameter_removed", True, "parameter removed")
            elif old is None:
                if _is_required_parameter(new):
                    self._emit(
                        endpoint, location, "required_parameter_added", True,
                        "required parameter added",
                    )
                else:
                    self._emit(
                        endpoint, location, "optional_parameter_added", False,
                        "optional parameter added",
                    )
            else:
                was_required, is_required = _is_required_parameter(old), _is_required_parameter(new)
                if is_required and not was_required:
                    self._emit(
                        endpoint, location, "parameter_became_required", True,
                        "parameter became required",
                    )
                elif was_required and not is_required:
                    self._emit(
                        endpoint, location, "parameter_became_optional", False,
                        "parameter became optional",
                    )
                self._diff_schema(
                    endpoint, f"{location}.schema", old.get("schema"), new.get("schema"),
                    _REQUEST,
                )

    def _diff_request_body(self, endpoint: tuple[str, str], old_raw: Any, new_raw: Any) -> None:
        if old_raw is None and new_raw is None:
            return
        location = "requestBody"
        old, new = self._resolve(_BASE, old_raw), self._resolve(_CANDIDATE, new_raw)
        if new_raw is None:
            self._emit(endpoint, location, "request_body_removed", True, "request body removed")
            return
        is_required = new.get("required") is True
        if old_raw is None:
            if is_required:
                self._emit(
                    endpoint, location, "required_request_body_added", True,
                    "required request body added",
                )
            else:
                self._emit(
                    endpoint, location, "optional_request_body_added", False,
                    "optional request body added",
                )
            return
        if is_required and old.get("required") is not True:
            self._emit(
                endpoint, location, "request_body_became_required", True,
                "request body became required",
            )
        self._diff_content(
            endpoint, location, _mapping(old.get("content")), _mapping(new.get("content")),
            _REQUEST,
        )

    def _diff_responses(
        self,
        endpoint: tuple[str, str],
        base_responses: Mapping[str, Any],
        cand_responses: Mapping[str, Any],
    ) -> None:
        base_by_code = {str(code): value for code, value in base_responses.items()}
        cand_by_code = {str(code): value for code, value in cand_responses.items()}
        for code in sorted(base_by_code.keys() | cand_by_code.keys()):
            location = f"responses[{code}]"
            if code not in cand_by_code:
                self._emit(endpoint, location, "response_removed", True, f"response {code} removed")
            elif code not in base_by_code:
                self._emit(endpoint, location, "response_added", False, f"response {code} added")
            else:
                old = self._resolve(_BASE, base_by_code[code])
                new = self._resolve(_CANDIDATE, cand_by_code[code])
                self._diff_content(
                    endpoint, location, _mapping(old.get("content")),
                    _mapping(new.get("content")), _RESPONSE,
                )

    def _diff_content(
        self,
        endpoint: tuple[str, str],
        location: str,
        base_content: Mapping[str, Any],
        cand_content: Mapping[str, Any],
        direction: str,
    ) -> None:
        for media_type in sorted(base_content.keys() | cand_content.keys()):
            media_location = f"{location}.content[{media_type}]"
            if media_type not in cand_content:
                self._emit(
                    endpoint, media_location, f"{direction}_media_type_removed", True,
                    f"media type {media_type} removed",
                )
            elif media_type not in base_content:
                self._emit(
                    endpoint, media_location, f"{direction}_media_type_added", False,
                    f"media type {media_type} added",
                )
            else:
                self._diff_schema(
                    endpoint, media_location,
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(cand_content[media_type]).get("schema"),
                    direction,
                )

    def _diff_schema(
        self,
        endpoint: tuple[str, str],
        location: str,
        old_raw: Any,
        new_raw: Any,
        direction: str,
        stack: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        refs = (_ref(old_raw), _ref(new_raw))
        if refs != (None, None):
            if refs in stack:
                return
            stack = stack | {refs}
        old, new = self._resolve(_BASE, old_raw), self._resolve(_CANDIDATE, new_raw)
        if old.get("type") != new.get("type"):
            self._emit(
                endpoint, location, "type_changed", True,
                f"type changed from {old.get('type')!r} to {new.get('type')!r}",
            )
            return
        self._diff_enum(endpoint, location, old.get("enum"), new.get("enum"), direction)
        self._diff_properties(endpoint, location, old, new, direction, stack)
        if "items" in old and "items" in new:
            self._diff_schema(
                endpoint, f"{location}[]", old["items"], new["items"], direction, stack
            )

    def _diff_enum(
        self, endpoint: tuple[str, str], location: str, old: Any, new: Any, direction: str
    ) -> None:
        """Report enum changes; a missing enum allows every value."""
        if not isinstance(new, list):
            if isinstance(old, list):
                self._emit(
                    endpoint, location, "enum_widened", direction == _RESPONSE,
                    "enum restriction removed",
                )
            return
        if not isinstance(old, list):
            self._emit(
                endpoint, location, "enum_narrowed", direction == _REQUEST,
                f"enum restricted to {_format_values(new)}",
            )
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self._emit(
                endpoint, location, "enum_narrowed", direction == _REQUEST,
                f"enum values removed: {_format_values(removed)}",
            )
        if added:
            self._emit(
                endpoint, location, "enum_widened", direction == _RESPONSE,
                f"enum values added: {_format_values(added)}",
            )

    def _diff_properties(
        self,
        endpoint: tuple[str, str],
        location: str,
        old: Mapping[str, Any],
        new: Mapping[str, Any],
        direction: str,
        stack: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(_list(old.get("required")))
        new_required = set(_list(new.get("required")))
        request = direction == _REQUEST
        for name in sorted(old_props.keys() | new_props.keys()):
            prop_location = f"{location}.{name}"
            if name not in new_props:
                self._emit(
                    endpoint, prop_location, "property_removed", True, "property removed"
                )
            elif name not in old_props:
                if request and name in new_required:
                    self._emit(
                        endpoint, prop_location, "required_property_added", True,
                        "required property added",
                    )
                elif request:
                    self._emit(
                        endpoint, prop_location, "optional_property_added", False,
                        "optional property added",
                    )
                else:
                    self._emit(
                        endpoint, prop_location, "property_added", False, "property added"
                    )
            else:
                was_required, is_required = name in old_required, name in new_required
                if is_required and not was_required:
                    self._emit(
                        endpoint, prop_location, "property_became_required", request,
                        "property became required",
                    )
                elif was_required and not is_required:
                    self._emit(
                        endpoint, prop_location, "property_became_optional", not request,
                        "property became optional",
                    )
                self._diff_schema(
                    endpoint, prop_location, old_props[name], new_props[name], direction, stack
                )
