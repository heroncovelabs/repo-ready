"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` with one :class:`OpenApiChange` per difference and
a boolean :attr:`OpenApiDiffReport.has_breaking_changes` gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and the HTTP methods under each path;
* operation ``parameters`` keyed by ``in`` and ``name`` (path-level
  parameters are inherited, operation-level ones override them);
* ``requestBody`` and its JSON-schema ``properties``, ``required``,
  ``type``, ``enum`` and ``items`` per media type, recursively;
* ``responses`` status codes and the same schema keywords per media type.

Local ``$ref`` pointers such as ``#/components/schemas/Pet`` are resolved
against their own document; recursive references are followed once.

A change is *breaking* when an existing client may stop working.  Breaking
kinds (see :data:`BREAKING_KINDS`):

* ``path_removed``, ``operation_removed``, ``response_removed`` (a status
  code), ``media_type_removed``;
* ``parameter_removed``, ``required_parameter_added``,
  ``parameter_became_required``;
* ``request_body_removed``, ``request_body_became_required`` (a new
  required body, or an optional body that is now required);
* ``required_request_field_added``, ``request_field_became_required``;
* ``response_field_removed``;
* ``type_changed``, ``enum_narrowed`` (an enum lost values or was
  introduced).

Non-breaking kinds: ``path_added``, ``operation_added``, ``response_added``,
``media_type_added``, ``parameter_added`` (optional),
``parameter_became_optional``, ``request_field_added`` (optional),
``request_field_became_optional``, ``request_field_removed`` (servers simply
stop reading it), ``response_field_added`` and ``enum_widened``.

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
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys under a path item, in specification order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_removed",
        "request_body_became_required",
        "media_type_removed",
        "required_request_field_added",
        "request_field_became_required",
        "response_field_removed",
        "type_changed",
        "enum_narrowed",
        "response_removed",
    }
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method, or ``""`` for path-level
    changes.  ``location`` is a dotted position inside the operation such as
    ``requestBody.application/json.properties.name`` (``""`` for the path or
    operation itself).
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

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _join(location: str, *tokens: str) -> str:
    return ".".join(part for part in (location, *tokens) if part)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers in ``node`` until a concrete mapping."""
    node = _mapping(node)
    seen: set[str] = set()
    while isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/"):
        ref = node["$ref"]
        if ref in seen:
            return {}
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(OpenApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add("path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add("path_added", path, "", "", f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.compare_path_item(path, _resolve(self.base, old_paths[path]), _resolve(self.candidate, new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = method.upper()
            if method in old_item and method not in new_item:
                self.add("operation_removed", path, label, "", f"{label} {path} was removed")
            elif method in new_item and method not in old_item:
                self.add("operation_added", path, label, "", f"{label} {path} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                ctx = (path, label)
                self.compare_parameters(
                    ctx,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request_body(ctx, old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(ctx, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _resolve(document, raw)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        ctx: tuple[str, str],
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        path, method = ctx
        for key in sorted(set(old_params) | set(new_params)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r} of {method} {path}"
            old_param, new_param = old_params.get(key), new_params.get(key)
            if new_param is None:
                self.add("parameter_removed", path, method, location, f"{label} was removed")
                continue
            new_required = bool(new_param.get("required")) or key[0] == "path"
            if old_param is None:
                kind = "required_parameter_added" if new_required else "parameter_added"
                state = "required" if new_required else "optional"
                self.add(kind, path, method, location, f"{label} was added as {state}")
                continue
            old_required = bool(old_param.get("required")) or key[0] == "path"
            if new_required and not old_required:
                self.add("parameter_became_required", path, method, location, f"{label} is now required")
            elif old_required and not new_required:
                self.add("parameter_became_optional", path, method, location, f"{label} is now optional")
            self.compare_schema(ctx, location, "request", old_param.get("schema"), new_param.get("schema"), frozenset())

    def compare_request_body(self, ctx: tuple[str, str], old_raw: object, new_raw: object) -> None:
        path, method = ctx
        if old_raw is None and new_raw is None:
            return
        old_body, new_body = _resolve(self.base, old_raw), _resolve(self.candidate, new_raw)
        if new_raw is None:
            self.add("request_body_removed", path, method, "requestBody", f"request body of {method} {path} was removed")
            return
        if new_body.get("required") and (old_raw is None or not old_body.get("required")):
            self.add(
                "request_body_became_required", path, method, "requestBody",
                f"request body of {method} {path} is now required",
            )
        self.compare_content(ctx, "requestBody", "request", old_body, new_body)

    def compare_responses(self, ctx: tuple[str, str], old_responses: Mapping, new_responses: Mapping) -> None:
        path, method = ctx
        # YAML loaders may parse status codes as ints; compare them as strings.
        old_by_status = {str(status): value for status, value in old_responses.items()}
        new_by_status = {str(status): value for status, value in new_responses.items()}
        for status in sorted(set(old_by_status) | set(new_by_status)):
            old_raw, new_raw = old_by_status.get(status), new_by_status.get(status)
            location = _join("responses", status)
            if new_raw is None:
                self.add("response_removed", path, method, location, f"response {status} of {method} {path} was removed")
            elif old_raw is None:
                self.add("response_added", path, method, location, f"response {status} of {method} {path} was added")
            else:
                self.compare_content(ctx, location, "response", _resolve(self.base, old_raw), _resolve(self.candidate, new_raw))

    def compare_content(self, ctx: tuple[str, str], location: str, direction: str, old: Mapping, new: Mapping) -> None:
        path, method = ctx
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(set(old_content) | set(new_content)):
            media_location = _join(location, media)
            if media not in new_content:
                self.add("media_type_removed", path, method, media_location, f"{media_location} was removed")
            elif media not in old_content:
                self.add("media_type_added", path, method, media_location, f"{media_location} was added")
            else:
                old_schema = _mapping(old_content[media]).get("schema")
                new_schema = _mapping(new_content[media]).get("schema")
                self.compare_schema(ctx, media_location, direction, old_schema, new_schema, frozenset())

    def compare_schema(
        self,
        ctx: tuple[str, str],
        location: str,
        direction: str,
        old_raw: object,
        new_raw: object,
        seen: frozenset[tuple[object, object]],
    ) -> None:
        path, method = ctx
        refs = (_mapping(old_raw).get("$ref"), _mapping(new_raw).get("$ref"))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old, new = _resolve(self.base, old_raw), _resolve(self.candidate, new_raw)
        where = location or f"{method} {path}"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add("type_changed", path, method, location, f"{where} type changed from {old['type']} to {new['type']}")
        self.compare_enum(ctx, location, old, new)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            field = _join(location, "properties", name)
            if name not in new_props:
                self.add(f"{direction}_field_removed", path, method, field, f"{field} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    self.add("required_request_field_added", path, method, field, f"{field} was added as required")
                else:
                    self.add(f"{direction}_field_added", path, method, field, f"{field} was added")
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    self.add("request_field_became_required", path, method, field, f"{field} is now required")
                elif direction == "request" and name in old_required and name not in new_required:
                    self.add("request_field_became_optional", path, method, field, f"{field} is now optional")
                self.compare_schema(ctx, field, direction, old_props[name], new_props[name], seen)

        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self.compare_schema(ctx, _join(location, "items"), direction, old["items"], new["items"], seen)

    def compare_enum(self, ctx: tuple[str, str], location: str, old: Mapping, new: Mapping) -> None:
        path, method = ctx
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        where = location or f"{method} {path}"
        if new_enum is None:
            self.add("enum_widened", path, method, location, f"{where} is no longer restricted to an enum")
            return
        if old_enum is None:
            self.add("enum_narrowed", path, method, location, f"{where} is now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", path, method, location, f"{where} enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add("enum_widened", path, method, location, f"{where} enum added {added}")


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
