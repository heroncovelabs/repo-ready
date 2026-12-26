"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`compare_openapi` returns an
:class:`OpenApiDiffResult` holding deterministic, sorted :class:`Change`
records and a ``has_breaking_changes`` gate verdict.

Breaking: removed paths/operations/response codes, newly required
parameters, newly required request fields, narrowed request enums, removed
response properties, changed property types.  Non-breaking: added paths,
operations, response codes, optional parameters or fields, widened enums.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Change", "OpenApiDiffResult", "compare_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    severity: str
    kind: str
    location: str
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffResult:
    changes: tuple[Change, ...] = field(default_factory=tuple)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    def as_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.as_dict() for c in self.changes],
        }


def _resolve(spec: dict, node: Any) -> dict:
    """Resolve local ``$ref`` pointers; unresolvable refs yield ``{}``."""
    seen: set[str] = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        cur: Any = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, dict) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, dict) else {}


def _params(spec: dict, path_item: dict, op: dict) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for src in (path_item.get("parameters"), op.get("parameters")):
        for raw in src or []:
            p = _resolve(spec, raw)
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
    return out


def _is_required(p: dict) -> bool:
    return p.get("in") == "path" or p.get("required") is True


def _diff_schema(
    b_spec: dict, c_spec: dict, base: Any, cand: Any, loc: str, role: str,
    out: list[Change], depth: int = 0,
) -> None:
    """Diff two schemas.  ``role`` is ``request`` or ``response``."""
    base = _resolve(b_spec, base)
    cand = _resolve(c_spec, cand)
    if depth > 16 or not base or not cand:
        return
    bt, ct = base.get("type"), cand.get("type")
    if bt and ct and bt != ct:
        out.append(Change(BREAKING, f"{role}_type_changed", loc, f"{bt} -> {ct}"))
        return

    be, ce = base.get("enum"), cand.get("enum")
    if isinstance(be, list) and isinstance(ce, list):
        bs = {repr(v) for v in be}
        cs = {repr(v) for v in ce}
        removed, added = sorted(bs - cs), sorted(cs - bs)
        if role == "request":
            if removed:
                out.append(Change(BREAKING, "enum_narrowed", loc, ", ".join(removed)))
            if added:
                out.append(Change(NON_BREAKING, "enum_widened", loc, ", ".join(added)))
        else:
            # Clients must handle every response value: new values break them.
            if added:
                out.append(Change(BREAKING, "enum_widened", loc, ", ".join(added)))
            if removed:
                out.append(Change(NON_BREAKING, "enum_narrowed", loc, ", ".join(removed)))
    elif be is None and isinstance(ce, list) and role == "request":
        out.append(Change(BREAKING, "enum_narrowed", loc, "enum constraint added"))

    bp = base.get("properties") if isinstance(base.get("properties"), dict) else {}
    cp = cand.get("properties") if isinstance(cand.get("properties"), dict) else {}
    breq = set(base.get("required") or [])
    creq = set(cand.get("required") or [])
    for name in sorted(set(bp) | set(cp)):
        ploc = f"{loc}.{name}"
        if name not in cp:
            if role == "response":
                out.append(Change(BREAKING, "response_property_removed", ploc))
            else:
                out.append(Change(NON_BREAKING, "request_property_removed", ploc))
        elif name not in bp:
            if role == "request" and name in creq:
                out.append(Change(BREAKING, "request_field_required_added", ploc))
            else:
                out.append(Change(NON_BREAKING, f"{role}_property_added", ploc))
        else:
            if role == "request" and name in creq and name not in breq:
                out.append(Change(BREAKING, "request_field_became_required", ploc))
            _diff_schema(b_spec, c_spec, bp[name], cp[name], ploc, role, out, depth + 1)
    if role == "request":
        for name in sorted(creq - set(cp) - set(bp) - breq):
            out.append(Change(BREAKING, "request_field_required_added", f"{loc}.{name}"))

    bi, ci = base.get("items"), cand.get("items")
    if isinstance(bi, dict) and isinstance(ci, dict):
        _diff_schema(b_spec, c_spec, bi, ci, f"{loc}[]", role, out, depth + 1)


def _media_schemas(spec: dict, container: dict) -> dict[str, Any]:
    content = container.get("content")
    if not isinstance(content, dict):
        return {}
    out: dict[str, Any] = {}
    for mt, media in content.items():
        schema = _resolve(spec, media).get("schema")
        if isinstance(schema, dict):
            out[str(mt)] = schema
    return out


def _diff_media(
    b_spec: dict, c_spec: dict, bc: dict, cc: dict, loc: str, role: str,
    out: list[Change],
) -> None:
    bs, cs = _media_schemas(b_spec, bc), _media_schemas(c_spec, cc)
    for mt in sorted(set(bs) | set(cs)):
        mloc = f"{loc} {mt}"
        if mt not in cs:
            out.append(Change(BREAKING, f"{role}_media_type_removed", mloc))
        elif mt not in bs:
            out.append(Change(NON_BREAKING, f"{role}_media_type_added", mloc))
        else:
            _diff_schema(b_spec, c_spec, bs[mt], cs[mt], mloc, role, out)


def _diff_operation(
    b_spec: dict, c_spec: dict, bpi: dict, cpi: dict, bop: dict, cop: dict,
    loc: str, out: list[Change],
) -> None:
    bparams = _params(b_spec, bpi, bop)
    cparams = _params(c_spec, cpi, cop)
    for key in sorted(set(bparams) | set(cparams)):
        ploc = f"{loc} parameter {key[0]}:{key[1]}"
        if key not in cparams:
            out.append(Change(NON_BREAKING, "parameter_removed", ploc))
        elif key not in bparams:
            if _is_required(cparams[key]):
                out.append(Change(BREAKING, "required_parameter_added", ploc))
            else:
                out.append(Change(NON_BREAKING, "optional_parameter_added", ploc))
        else:
            b_req, c_req = _is_required(bparams[key]), _is_required(cparams[key])
            if c_req and not b_req:
                out.append(Change(BREAKING, "parameter_became_required", ploc))
            elif b_req and not c_req:
                out.append(Change(NON_BREAKING, "parameter_became_optional", ploc))
            _diff_schema(
                b_spec, c_spec, bparams[key].get("schema"), cparams[key].get("schema"),
                ploc, "request", out,
            )

    brb = _resolve(b_spec, bop.get("requestBody"))
    crb = _resolve(c_spec, cop.get("requestBody"))
    rloc = f"{loc} request"
    if crb and not brb:
        if crb.get("required"):
            out.append(Change(BREAKING, "required_request_body_added", rloc))
        else:
            out.append(Change(NON_BREAKING, "optional_request_body_added", rloc))
    elif brb and not crb:
        out.append(Change(NON_BREAKING, "request_body_removed", rloc))
    elif brb and crb:
        if crb.get("required") and not brb.get("required"):
            out.append(Change(BREAKING, "request_body_became_required", rloc))
        _diff_media(b_spec, c_spec, brb, crb, rloc, "request", out)

    bres = bop.get("responses") if isinstance(bop.get("responses"), dict) else {}
    cres = cop.get("responses") if isinstance(cop.get("responses"), dict) else {}
    for code in sorted(set(bres) | set(cres), key=str):
        cloc = f"{loc} response {code}"
        if code not in cres:
            out.append(Change(BREAKING, "response_removed", cloc))
        elif code not in bres:
            out.append(Change(NON_BREAKING, "response_added", cloc))
        else:
            _diff_media(
                b_spec, c_spec, _resolve(b_spec, bres[code]), _resolve(c_spec, cres[code]),
                cloc, "response", out,
            )


def compare_openapi(base: dict, candidate: dict) -> OpenApiDiffResult:
    """Compare ``base`` with ``candidate`` and return sorted change records."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be OpenAPI documents (dicts)")
    bpaths = base.get("paths") if isinstance(base.get("paths"), dict) else {}
    cpaths = candidate.get("paths") if isinstance(candidate.get("paths"), dict) else {}
    out: list[Change] = []
    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            out.append(Change(BREAKING, "path_removed", path))
            continue
        if path not in bpaths:
            out.append(Change(NON_BREAKING, "path_added", path))
            continue
        bpi, cpi = _resolve(base, bpaths[path]), _resolve(candidate, cpaths[path])
        for method in HTTP_METHODS:
            bop = bpi.get(method) if isinstance(bpi.get(method), dict) else None
            cop = cpi.get(method) if isinstance(cpi.get(method), dict) else None
            loc = f"{method.upper()} {path}"
            if bop is not None and cop is None:
                out.append(Change(BREAKING, "operation_removed", loc))
            elif bop is None and cop is not None:
                out.append(Change(NON_BREAKING, "operation_added", loc))
            elif bop is not None and cop is not None:
                _diff_operation(base, candidate, bpi, cpi, bop, cop, loc, out)
    out.sort(key=lambda c: (c.location, c.kind, c.severity, c.detail))
    return OpenApiDiffResult(tuple(out))
