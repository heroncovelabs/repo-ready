"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
spec (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

The supported subset covers, per endpoint (path + HTTP method):

* the endpoint itself (``endpoint_removed`` is breaking);
* parameters, merged from the path item and the operation and keyed by
  ``in`` and ``name`` (path parameters always count as required);
* the request body: its ``required`` flag, media types and schemas;
* responses: status codes, media types and schemas.

Schemas are compared recursively through ``properties`` and ``items``.  In a
request a newly required field, a field that became required, a narrowed
enum or a changed type is breaking, while a new optional field is not.  In a
response a removed property, a narrowed enum or a changed type is breaking,
while a new property is not.  Local ``$ref`` pointers (``#/...``) are
followed with a cycle guard; other references are not resolved and the
schemas behind them are skipped.

Each change's ``location`` is a dotted path inside the endpoint, such as
``parameters.query.limit``, ``requestBody.application/json.user.zip`` or
``responses.200.application/json.items[].id``; it is empty for changes to
the endpoint itself.  Changes are sorted by path, method, location, kind in
:data:`CHANGE_KINDS` order and message, so the report depends only on the
documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "parameter_removed",
    "required_parameter_added",
    "optional_parameter_added",
    "parameter_became_required",
    "parameter_became_optional",
    "request_body_became_required",
    "request_body_became_optional",
    "response_status_removed",
    "response_status_added",
    "media_type_removed",
    "media_type_added",
    "request_field_removed",
    "required_request_field_added",
    "optional_request_field_added",
    "request_field_became_required",
    "request_field_became_optional",
    "response_property_removed",
    "response_property_added",
    "type_changed",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "response_status_removed",
        "media_type_removed",
        "required_request_field_added",
        "request_field_became_required",
        "response_property_removed",
        "type_changed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate specs."""

    kind: str
    path: str
    method: str
    location: str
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


def _check_spec(spec: object, label: str) -> Mapping:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    version = spec.get("openapi")
    if version is not None and not str(version).startswith("3."):
        raise ValueError(f"{label} is OpenAPI {version}, only 3.x is supported")
    return spec


def _deref(spec: Mapping, node: object, seen: frozenset[str]) -> tuple[Mapping | None, frozenset[str]]:
    """Follow local ``$ref`` pointers from ``node``.

    Returns the target mapping, or ``None`` when it is missing, not a
    mapping, external or already visited along this walk, together with the
    references visited so far.
    """
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return None, seen
        seen = seen | {ref}
        node = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            node = node.get(token) if isinstance(node, Mapping) else None
    return (node if isinstance(node, Mapping) else None), seen


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, endpoint: tuple[str, str], location: str, message: str) -> None:
        path, method = endpoint
        self.changes.append(ApiChange(kind, path, method, location, kind in BREAKING_KINDS, message))

    def compare(self) -> None:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item = old_paths.get(path) or {}
            new_item = new_paths.get(path) or {}
            for method in HTTP_METHODS:
                old_op, new_op = old_item.get(method), new_item.get(method)
                endpoint = (path, method.upper())
                label = f"{method.upper()} {path}"
                if old_op is not None and new_op is None:
                    self.add("endpoint_removed", endpoint, "", f"{label} was removed")
                elif old_op is None and new_op is not None:
                    self.add("endpoint_added", endpoint, "", f"{label} was added")
                elif old_op is not None:
                    self.compare_parameters(endpoint, old_item, old_op, new_item, new_op)
                    self.compare_request_body(endpoint, old_op, new_op)
                    self.compare_responses(endpoint, old_op, new_op)

    def parameters(self, spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter, _ = _deref(spec, raw, frozenset())
            if parameter is not None and "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, endpoint: tuple[str, str], old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                self.add("parameter_removed", endpoint, location, f"{label} was removed")
                continue
            new_required = new.get("required") is True or key[0] == "path"
            if old is None:
                if new_required:
                    self.add("required_parameter_added", endpoint, location, f"required {label} was added")
                else:
                    self.add("optional_parameter_added", endpoint, location, f"optional {label} was added")
                continue
            old_required = old.get("required") is True or key[0] == "path"
            if new_required and not old_required:
                self.add("parameter_became_required", endpoint, location, f"{label} is now required")
            elif old_required and not new_required:
                self.add("parameter_became_optional", endpoint, location, f"{label} is no longer required")
            self.compare_schema(endpoint, location, old.get("schema"), new.get("schema"), response=False)

    def compare_request_body(self, endpoint: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_body = _deref(self.base, old_op.get("requestBody"), frozenset())[0] or {}
        new_body = _deref(self.candidate, new_op.get("requestBody"), frozenset())[0] or {}
        old_required, new_required = old_body.get("required") is True, new_body.get("required") is True
        if new_required and not old_required:
            self.add("request_body_became_required", endpoint, "requestBody", "request body is now required")
        elif old_required and not new_required:
            self.add("request_body_became_optional", endpoint, "requestBody", "request body is no longer required")
        self.compare_content(endpoint, "requestBody", old_body, new_body, response=False)

    def compare_responses(self, endpoint: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(status): value for status, value in (old_op.get("responses") or {}).items()}
        new_responses = {str(status): value for status, value in (new_op.get("responses") or {}).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"responses.{status}"
            if status not in new_responses:
                self.add("response_status_removed", endpoint, location, f"response {status} was removed")
            elif status not in old_responses:
                self.add("response_status_added", endpoint, location, f"response {status} was added")
            else:
                old = _deref(self.base, old_responses[status], frozenset())[0]
                new = _deref(self.candidate, new_responses[status], frozenset())[0]
                if old is not None and new is not None:
                    self.compare_content(endpoint, location, old, new, response=True)

    def compare_content(
        self, endpoint: tuple[str, str], location: str, old: Mapping, new: Mapping, *, response: bool
    ) -> None:
        old_content, new_content = old.get("content") or {}, new.get("content") or {}
        for media in sorted(set(old_content) | set(new_content)):
            media_location = _join(location, media)
            if media not in new_content:
                self.add("media_type_removed", endpoint, media_location, f"{media_location} was removed")
            elif media not in old_content:
                self.add("media_type_added", endpoint, media_location, f"{media_location} was added")
            else:
                old_schema = (old_content[media] or {}).get("schema")
                new_schema = (new_content[media] or {}).get("schema")
                self.compare_schema(endpoint, media_location, old_schema, new_schema, response=response)

    def compare_schema(
        self,
        endpoint: tuple[str, str],
        location: str,
        old: object,
        new: object,
        *,
        response: bool,
        old_seen: frozenset[str] = frozenset(),
        new_seen: frozenset[str] = frozenset(),
    ) -> None:
        old, old_seen = _deref(self.base, old, old_seen)
        new, new_seen = _deref(self.candidate, new, new_seen)
        if old is None or new is None:
            return
        if old.get("type") != new.get("type"):
            self.add(
                "type_changed", endpoint, location,
                f"{location} type changed from {old.get('type')} to {new.get('type')}",
            )
        self.compare_enum(endpoint, location, old.get("enum"), new.get("enum"))

        old_props, new_props = old.get("properties") or {}, new.get("properties") or {}
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_props) - set(new_props)):
            field = _join(location, name)
            kind = "response_property_removed" if response else "request_field_removed"
            self.add(kind, endpoint, field, f"{field} was removed")
        for name in sorted(set(new_props) - set(old_props)):
            field = _join(location, name)
            if response:
                self.add("response_property_added", endpoint, field, f"{field} was added")
            elif name in new_required:
                self.add("required_request_field_added", endpoint, field, f"required field {field} was added")
            else:
                self.add("optional_request_field_added", endpoint, field, f"optional field {field} was added")
        kept = set(old_props) & set(new_props)
        if not response:
            for name in sorted(kept & (new_required - old_required)):
                field = _join(location, name)
                self.add("request_field_became_required", endpoint, field, f"{field} is now required")
            for name in sorted(kept & (old_required - new_required)):
                field = _join(location, name)
                self.add("request_field_became_optional", endpoint, field, f"{field} is no longer required")
        for name in sorted(kept):
            self.compare_schema(
                endpoint, _join(location, name), old_props[name], new_props[name],
                response=response, old_seen=old_seen, new_seen=new_seen,
            )
        if "items" in old and "items" in new:
            self.compare_schema(
                endpoint, f"{location}[]", old["items"], new["items"],
                response=response, old_seen=old_seen, new_seen=new_seen,
            )

    def compare_enum(self, endpoint: tuple[str, str], location: str, old_enum: object, new_enum: object) -> None:
        if old_enum is None and new_enum is None:
            return
        if old_enum is None:
            self.add("enum_narrowed", endpoint, location, f"{location} is now restricted to an enum")
            return
        if new_enum is None:
            self.add("enum_widened", endpoint, location, f"{location} is no longer restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", endpoint, location, f"{location} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add("enum_widened", endpoint, location, f"{location} enum added {added}")


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, _KIND_ORDER[change.kind], change.message)


def diff_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` spec to the ``candidate`` spec.

    Args:
        base: The currently published OpenAPI 3.x document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A report whose ``changes`` are sorted deterministically and whose
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When a spec is not a mapping.
        ValueError: When a spec declares an ``openapi`` version other than 3.x.
    """
    differ = _Differ(_check_spec(base, "base"), _check_spec(candidate, "candidate"))
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
