"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a *base* and a
*candidate* OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` verdict suitable for a CI gate.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP method operations;
* ``parameters`` (path-level and operation-level, keyed by ``in`` and
  ``name``), their ``required`` flag and their schemas;
* ``requestBody``: its ``required`` flag, media types and schemas;
* ``responses``: status codes, media types and schemas.

Schemas are compared on ``type``, ``enum``, ``properties``, ``required`` and
``items``, recursing into nested properties and array items.  Local
``$ref`` pointers (``#/components/...``) are resolved against the document
they appear in; recursive references are followed once.

A change is *breaking* when an existing client may stop working:

* a path, operation, response status code or media type was removed;
* a request body was removed, or became required;
* a required parameter or request field was added, or an existing one
  became required;
* a schema ``type`` changed or an ``enum`` was narrowed;
* a response property was removed or stopped being required;
* a response ``enum`` was widened (clients may receive unknown values).

Everything else, such as new endpoints, new optional parameters and new
optional request fields, is non-breaking.  Changes are sorted by API path,
method, location and kind, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` is the API path (such as ``/pets/{id}``) and ``method`` the
    lower-case HTTP method, empty for path-level changes.  ``location``
    points inside the operation, for example ``parameters.query.limit`` or
    ``requestBody.application/json.owner.name``; it is empty for changes to
    the operation itself.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _ref_of(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


def _resolve(spec: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; unresolvable nodes become ``{}``."""
    seen: set[str] = set()
    while (ref := _ref_of(node)) is not None:
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            node = node.get(token) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def _join(location: str, token: str) -> str:
    return f"{location}.{token}" if location else token


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path_item(
                    path, _resolve(self.base, base_paths[path]), _resolve(self.candidate, candidate_paths[path])
                )

    def compare_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.add(path, method, "", "operation_removed", True, f"{label} was removed")
            elif method in candidate_item and method not in base_item:
                self.add(path, method, "", "operation_added", False, f"{label} was added")
            elif method in base_item:
                base_operation = _resolve(self.base, base_item[method])
                candidate_operation = _resolve(self.candidate, candidate_item[method])
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.compare_request_body(path, method, base_operation, candidate_operation)
                self.compare_responses(path, method, base_operation, candidate_operation)

    @staticmethod
    def parameters(spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters; the latter win."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = _resolve(spec, raw)
            if "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_parameters) | set(candidate_parameters)):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_parameters:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
                continue
            candidate_required = _is_required(candidate_parameters[key])
            if key not in base_parameters:
                state = "required" if candidate_required else "optional"
                self.add(path, method, location, "parameter_added", candidate_required, f"{state} {label} was added")
                continue
            base_required = _is_required(base_parameters[key])
            if candidate_required and not base_required:
                self.add(path, method, location, "parameter_required_added", True, f"{label} is now required")
            elif base_required and not candidate_required:
                self.add(path, method, location, "parameter_required_removed", False, f"{label} is no longer required")
            self.compare_schema(
                path, method, location, _REQUEST,
                base_parameters[key].get("schema"), candidate_parameters[key].get("schema"),
            )

    def compare_request_body(self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping) -> None:
        location = "requestBody"
        if "requestBody" not in base_operation and "requestBody" not in candidate_operation:
            return
        if "requestBody" not in candidate_operation:
            self.add(path, method, location, "request_body_removed", True, "request body was removed")
            return
        candidate_body = _resolve(self.candidate, candidate_operation["requestBody"])
        candidate_required = candidate_body.get("required") is True
        if "requestBody" not in base_operation:
            state = "required" if candidate_required else "optional"
            self.add(path, method, location, "request_body_added", candidate_required, f"{state} request body was added")
            return
        base_body = _resolve(self.base, base_operation["requestBody"])
        base_required = base_body.get("required") is True
        if candidate_required and not base_required:
            self.add(path, method, location, "request_body_required_added", True, "request body is now required")
        elif base_required and not candidate_required:
            self.add(path, method, location, "request_body_required_removed", False, "request body is no longer required")
        self.compare_content(path, method, location, _REQUEST, base_body, candidate_body)

    def compare_responses(self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping) -> None:
        base_responses = {str(code): value for code, value in (base_operation.get("responses") or {}).items()}
        candidate_responses = {str(code): value for code, value in (candidate_operation.get("responses") or {}).items()}
        for code in sorted(set(base_responses) | set(candidate_responses)):
            location = f"responses.{code}"
            if code not in candidate_responses:
                self.add(path, method, location, "response_removed", True, f"response {code} was removed")
            elif code not in base_responses:
                self.add(path, method, location, "response_added", False, f"response {code} was added")
            else:
                self.compare_content(
                    path, method, location, _RESPONSE,
                    _resolve(self.base, base_responses[code]), _resolve(self.candidate, candidate_responses[code]),
                )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, base_owner: Mapping, candidate_owner: Mapping
    ) -> None:
        base_content = base_owner.get("content") or {}
        candidate_content = candidate_owner.get("content") or {}
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = _join(location, media_type)
            if media_type not in candidate_content:
                self.add(path, method, media_location, "media_type_removed", True, f"{direction} media type {media_type} was removed")
            elif media_type not in base_content:
                self.add(path, method, media_location, "media_type_added", False, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    path, method, media_location, direction,
                    (base_content[media_type] or {}).get("schema"), (candidate_content[media_type] or {}).get("schema"),
                )

    def compare_schema(
        self, path: str, method: str, location: str, direction: str,
        base_node: object, candidate_node: object, active: frozenset = frozenset(),
    ) -> None:
        refs = (_ref_of(base_node), _ref_of(candidate_node))
        if refs in active:
            return
        if refs != (None, None):
            active = active | {refs}
        base = _resolve(self.base, base_node)
        candidate = _resolve(self.candidate, candidate_node)
        request = direction == _REQUEST

        if base.get("type") != candidate.get("type"):
            self.add(
                path, method, location, "type_changed", True,
                f"{direction} schema {location} type changed from {base.get('type')} to {candidate.get('type')}",
            )
        self.compare_enum(path, method, location, direction, base.get("enum"), candidate.get("enum"))

        base_properties = base.get("properties") or {}
        candidate_properties = candidate.get("properties") or {}
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_properties) | set(candidate_properties)):
            field = _join(location, name)
            if name not in candidate_properties:
                self.add(path, method, field, "property_removed", True, f"{direction} field {field} was removed")
            elif name not in base_properties:
                required = request and name in candidate_required
                state = "required" if required else "optional"
                self.add(path, method, field, "property_added", required, f"{state} {direction} field {field} was added")
            else:
                if name in candidate_required and name not in base_required:
                    self.add(path, method, field, "required_added", request, f"{direction} field {field} is now required")
                elif name in base_required and name not in candidate_required:
                    self.add(
                        path, method, field, "required_removed", not request,
                        f"{direction} field {field} is no longer required",
                    )
                self.compare_schema(
                    path, method, field, direction, base_properties[name], candidate_properties[name], active
                )

        if "items" in base and "items" in candidate:
            self.compare_schema(
                path, method, _join(location, "[]"), direction, base["items"], candidate["items"], active
            )

    def compare_enum(
        self, path: str, method: str, location: str, direction: str, base_enum: object, candidate_enum: object
    ) -> None:
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            removed, added = [], ["<any>"]
        elif base_enum is None:
            removed, added = ["<any>"], []
        else:
            removed = [value for value in base_enum if value not in candidate_enum]
            added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.add(
                path, method, location, "enum_narrowed", True,
                f"{direction} schema {location} enum dropped {', '.join(map(repr, removed))}",
            )
        if added:
            self.add(
                path, method, location, "enum_widened", direction == _RESPONSE,
                f"{direction} schema {location} enum added {', '.join(map(repr, added))}",
            )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document, as a mapping.
        candidate: The proposed OpenAPI 3.x document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when at least one change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
