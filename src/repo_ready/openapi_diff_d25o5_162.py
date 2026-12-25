"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and a
``has_breaking_changes`` gate verdict.

Only a subset of OpenAPI is compared:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation parameters, merged with path-level parameters and keyed by
  ``in`` and ``name``;
* ``requestBody`` schemas per media type;
* ``responses`` status codes and their schemas per media type.

Schemas are compared through ``properties`` (recursively), ``items``,
``required``, ``type`` and ``enum``.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved against the owning document;
recursive references are followed once.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``path_removed`` / ``operation_removed``
    An endpoint or one of its HTTP methods is gone.
``parameter_added_required`` / ``parameter_became_required``
    A request parameter must now be sent.
``parameter_removed``
    A request parameter the client may send is no longer accepted.
``request_body_became_required`` / ``media_type_removed``
    A request body must now be sent, or a content type is no longer offered.
``property_added_required`` / ``property_became_required``
    A request schema field must now be sent.
``property_removed``
    A schema field is gone (request or response).
``enum_narrowed`` / ``type_changed``
    A schema accepts fewer values or a different type.
``response_removed``
    A response status code is no longer returned.

Every other kind (``path_added``, ``operation_added``,
``parameter_added_optional``, ``parameter_became_optional``,
``request_body_became_optional``, ``media_type_added``,
``property_added_optional``, ``property_added``, ``property_became_optional``,
``enum_widened``, ``response_added``) is non-breaking.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised under a path item, in OpenAPI order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_added_required",
        "parameter_became_required",
        "parameter_removed",
        "request_body_became_required",
        "media_type_removed",
        "property_added_required",
        "property_became_required",
        "property_removed",
        "enum_narrowed",
        "type_changed",
        "response_removed",
    }
)

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` name the endpoint (``method`` is empty for
    path-level changes).  ``location`` points inside the operation, for
    example ``parameters.query.limit`` or
    ``requestBody.application/json.properties.user.properties.name``.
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
class OpenApiDiffReport:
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
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(location: str, *parts: str) -> str:
    return ".".join(part for part in (location, *parts) if part)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) - set(candidate_paths)):
            self.add(path, "", "", "path_removed", f"path {path} was removed")
        for path in sorted(set(candidate_paths) - set(base_paths)):
            self.add(path, "", "", "path_added", f"path {path} was added")
        for path in sorted(set(base_paths) & set(candidate_paths)):
            self.compare_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            endpoint = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.add(path, method, "", "operation_removed", f"{endpoint} was removed")
            elif old_op is None and new_op is not None:
                self.add(path, method, "", "operation_added", f"{endpoint} was added")
            elif old_op is not None:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(
                    path, method,
                    self.resolve(self.base, old_op.get("requestBody")),
                    self.resolve(self.candidate, new_op.get("requestBody")),
                )
                self.compare_responses(
                    path, method, _mapping(old_op.get("responses")), _mapping(new_op.get("responses"))
                )

    def resolve(self, document: Mapping, node: object, seen: frozenset[str] = frozenset()) -> Mapping:
        """Follow local ``$ref`` pointers; return ``{}`` for unresolvable or cyclic ones."""
        node = _mapping(node)
        ref = node.get("$ref")
        if not isinstance(ref, str):
            return node
        if ref in seen or not ref.startswith("#/"):
            return {}
        target: object = document
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        return self.resolve(document, target, seen | {ref})

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
        merged: dict[str, Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = self.resolve(document, raw)
            if "name" in parameter and "in" in parameter:
                merged[f"{parameter['in']}.{parameter['name']}"] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str, old: dict[str, Mapping], new: dict[str, Mapping]
    ) -> None:
        for key in sorted(set(old) - set(new)):
            self.add(path, method, f"parameters.{key}", "parameter_removed", f"parameter {key} was removed")
        for key in sorted(set(new) - set(old)):
            if new[key].get("required") is True:
                self.add(path, method, f"parameters.{key}", "parameter_added_required",
                         f"required parameter {key} was added")
            else:
                self.add(path, method, f"parameters.{key}", "parameter_added_optional",
                         f"optional parameter {key} was added")
        for key in sorted(set(old) & set(new)):
            location = f"parameters.{key}"
            was_required = old[key].get("required") is True
            is_required = new[key].get("required") is True
            if is_required and not was_required:
                self.add(path, method, location, "parameter_became_required", f"parameter {key} is now required")
            elif was_required and not is_required:
                self.add(path, method, location, "parameter_became_optional", f"parameter {key} is now optional")
            self.compare_schema(
                path, method, location, _REQUEST,
                self.resolve(self.base, old[key].get("schema")),
                self.resolve(self.candidate, new[key].get("schema")),
                frozenset(),
            )

    def compare_request_body(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        was_required = old.get("required") is True
        is_required = new.get("required") is True
        if is_required and not was_required:
            self.add(path, method, "requestBody", "request_body_became_required", "request body is now required")
        elif was_required and not is_required:
            self.add(path, method, "requestBody", "request_body_became_optional", "request body is now optional")
        self.compare_content(path, method, "requestBody", _REQUEST, old, new)

    def compare_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        for status in sorted(set(old) - set(new), key=str):
            self.add(path, method, f"responses.{status}", "response_removed", f"response {status} was removed")
        for status in sorted(set(new) - set(old), key=str):
            self.add(path, method, f"responses.{status}", "response_added", f"response {status} was added")
        for status in sorted(set(old) & set(new), key=str):
            self.compare_content(
                path, method, f"responses.{status}", _RESPONSE,
                self.resolve(self.base, old[status]),
                self.resolve(self.candidate, new[status]),
            )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(set(old_content) - set(new_content)):
            self.add(path, method, _join(location, media), "media_type_removed", f"media type {media} was removed")
        for media in sorted(set(new_content) - set(old_content)):
            self.add(path, method, _join(location, media), "media_type_added", f"media type {media} was added")
        for media in sorted(set(old_content) & set(new_content)):
            self.compare_schema(
                path, method, _join(location, media), direction,
                self.resolve(self.base, _mapping(old_content[media]).get("schema")),
                self.resolve(self.candidate, _mapping(new_content[media]).get("schema")),
                frozenset(),
            )

    def compare_schema(
        self, path: str, method: str, location: str, direction: str,
        old: Mapping, new: Mapping, seen: frozenset[str],
    ) -> None:
        # Equal schemas may still differ behind a shared ``$ref``, so no equality
        # shortcut; recursive ``$ref`` schemas resolve to the same pair again.
        signature = _canonical([old, new])
        if signature in seen:
            return
        seen = seen | {signature}
        where = location or "schema"

        if old.get("type") != new.get("type") and old.get("type") is not None:
            self.add(path, method, location, "type_changed",
                     f"{where} type changed from {old.get('type')} to {new.get('type')}")

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is not None or new_enum is not None:
            old_values = {_canonical(value) for value in old_enum or ()}
            new_values = {_canonical(value) for value in new_enum or ()}
            if new_enum is not None and (old_enum is None or old_values - new_values):
                dropped = ", ".join(sorted(old_values - new_values)) or "unrestricted values"
                self.add(path, method, location, "enum_narrowed", f"{where} enum dropped {dropped}")
            if old_enum is not None and (new_enum is None or new_values - old_values):
                added = ", ".join(sorted(new_values - old_values)) or "unrestricted values"
                self.add(path, method, location, "enum_widened", f"{where} enum added {added}")

        self.compare_properties(path, method, location, direction, old, new, seen)

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, _join(location, "items"), direction,
                self.resolve(self.base, old["items"]), self.resolve(self.candidate, new["items"]), seen,
            )

    def compare_properties(
        self, path: str, method: str, location: str, direction: str,
        old: Mapping, new: Mapping, seen: frozenset[str],
    ) -> None:
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())

        for name in sorted(set(old_properties) - set(new_properties)):
            field = _join(location, "properties", name)
            self.add(path, method, field, "property_removed", f"{direction} field {field} was removed")
        for name in sorted(set(new_properties) - set(old_properties)):
            field = _join(location, "properties", name)
            if direction == _RESPONSE:
                self.add(path, method, field, "property_added", f"response field {field} was added")
            elif name in new_required:
                self.add(path, method, field, "property_added_required", f"required request field {field} was added")
            else:
                self.add(path, method, field, "property_added_optional", f"optional request field {field} was added")
        for name in sorted(set(old_properties) & set(new_properties)):
            field = _join(location, "properties", name)
            if direction == _REQUEST:
                if name in new_required and name not in old_required:
                    self.add(path, method, field, "property_became_required", f"request field {field} is now required")
                elif name in old_required and name not in new_required:
                    self.add(path, method, field, "property_became_optional", f"request field {field} is now optional")
            self.compare_schema(
                path, method, field, direction,
                self.resolve(self.base, old_properties[name]),
                self.resolve(self.candidate, new_properties[name]),
                seen,
            )


def _sort_key(change: ApiChange) -> tuple[str, int, str, str]:
    method_order = HTTP_METHODS.index(change.method) + 1 if change.method else 0
    return (change.path, method_order, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` OpenAPI document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        would break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
