"""Licence check and SBOM of the product install (Phase 0 gate; not product code).

    uv run python tools/licences.py check               # exit 1 on a licence off the policy
    uv run python tools/licences.py sbom sbom.cdx.json  # CycloneDX 1.5 with licences

The package list is `uv export` of the lock for the core dependencies and the product
groups (`rfdetr`, `embedding`), with each package's platform marker. Licences come from
the installed packages' metadata (`License-Expression`, else `License`, else the licence
classifiers), or from `tools/licence_policy.toml` where the metadata names none. Run it
in an environment synced with those groups: a package whose marker holds here but which
is not installed fails the check. Native libraries inside wheels are not covered
(docs/licensing.md).
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib.metadata as md
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Any

from packaging.markers import Marker

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "tools" / "licence_policy.toml"
PRODUCT_GROUPS = ("rfdetr", "embedding")

# `License` field values seen in the product install, as SPDX.
ALIASES = {
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache 2.0 license": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "bsd 3-clause license": "BSD-3-Clause",
    "isc license": "ISC",
    "mit": "MIT",
    "mit license": "MIT",
    "psfl": "PSF-2.0",
}
# Licence classifiers (the part after the last ` :: `) that name one licence. "BSD
# License" and "OSI Approved" do not, so they map to nothing.
CLASSIFIERS = {
    "Apache Software License": "Apache-2.0",
    "ISC License (ISCL)": "ISC",
    "MIT License": "MIT",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "Python Software Foundation License": "PSF-2.0",
}

# Statuses of a checked package; the ones in FAILING fail the check.
OK, OVERRIDE, EXCEPTION, OTHER_PLATFORM = "ok", "override", "exception", "other platform"
MISSING, STALE_OVERRIDE, UNKNOWN, NOT_ALLOWED = (
    "not installed",
    "override for another version",
    "no licence found",
    "licence not allowed",
)
FAILING = {MISSING, STALE_OVERRIDE, UNKNOWN, NOT_ALLOWED}


@dataclass(frozen=True)
class Override:
    licence: str
    version: str
    source: str


@dataclass(frozen=True)
class Policy:
    allowed: frozenset[str]
    override: Mapping[str, Override]
    exception: Mapping[str, str]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Policy:
        unknown = set(d) - {"allowed", "override", "exception"}
        if unknown:
            raise ValueError(f"licence policy: unknown keys {sorted(unknown)}")
        overrides = {}
        for name, o in d.get("override", {}).items():
            extra = set(o) - {"licence", "version", "source"}
            if extra:
                raise ValueError(f"licence policy: override {name}: unknown keys {sorted(extra)}")
            overrides[name] = Override(str(o["licence"]), str(o["version"]), str(o["source"]))
        return cls(
            allowed=frozenset(d["allowed"]),
            override=overrides,
            exception={str(k): str(v) for k, v in d.get("exception", {}).items()},
        )

    @classmethod
    def load(cls, path: Path = POLICY) -> Policy:
        return cls.from_dict(tomllib.loads(path.read_text(encoding="utf8")))

    def exception_for(self, name: str) -> str | None:
        return next((v for k, v in self.exception.items() if fnmatch.fnmatch(name, k)), None)


@dataclass(frozen=True)
class Component:
    """One package of the export: name, locked version, platform marker (None: always)."""

    name: str
    version: str
    marker: str | None = None


@dataclass(frozen=True)
class Result:
    name: str
    version: str
    status: str
    licence: str | None
    note: str = ""


def declared(meta: Message) -> str | None:
    """The SPDX licence expression a package's metadata declares, or None."""
    expr = (meta.get("License-Expression") or "").strip()
    if expr:
        return expr
    field = (meta.get("License") or "").strip()
    first = field.splitlines()[0].strip() if field else ""
    if first.lower() in ALIASES:  # a name, or a full licence text under its title
        return ALIASES[first.lower()]
    if field and "\n" not in field and _spdx_like(field):  # an expression in `License`
        return field
    tails = {
        c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
    }
    mapped = {CLASSIFIERS.get(t) for t in tails}
    if len(mapped) == 1 and None not in mapped:
        return mapped.pop()
    return None


SPDX_ID = re.compile(r"[A-Za-z0-9.+-]+( WITH [A-Za-z0-9.+-]+)?")


def _spdx_like(expr: str) -> bool:
    """True if ``expr`` reads as an SPDX expression: ids joined by AND, OR and WITH."""
    try:
        return all(SPDX_ID.fullmatch(t) for alt in terms(expr) for t in alt)
    except ValueError:
        return False


def terms(expr: str) -> list[list[str]]:
    """``A AND B OR C`` as ``[["A", "B"], ["C"]]`` (AND binds tighter, as in SPDX); ``X WITH
    Y`` stays one term. Parentheses are refused: no package needs them so far."""
    if "(" in expr or ")" in expr:
        raise ValueError(f"licence expression with parentheses: {expr!r}")
    return [[t.strip() for t in alt.split(" AND ")] for alt in expr.split(" OR ")]


def is_allowed(expr: str, allowed: Iterable[str]) -> bool:
    ok = set(allowed)
    return any(all(t in ok for t in alt) for alt in terms(expr))


def check(
    components: Iterable[Component],
    installed: Callable[[str], tuple[str, Message] | None],
    policy: Policy,
    on_platform: Callable[[str], bool] = lambda marker: Marker(marker).evaluate(),
) -> list[Result]:
    """One result per component. ``installed(name)``: its installed version and metadata,
    or None; ``on_platform(marker)``: whether the marker holds here."""
    results = []
    for c in components:
        if c.marker is not None and not on_platform(c.marker):
            results.append(Result(c.name, c.version, OTHER_PLATFORM, None, c.marker))
            continue
        exception = policy.exception_for(c.name)
        if exception is not None:
            results.append(Result(c.name, c.version, EXCEPTION, None, exception))
            continue
        found = installed(c.name)
        if found is None:
            results.append(Result(c.name, c.version, MISSING, None, "sync the product groups"))
            continue
        version, meta = found
        if version != c.version:  # its marker holds here, so this version should be in
            note = f"installed {version}; sync with the lock"
            results.append(Result(c.name, c.version, MISSING, None, note))
            continue
        override = policy.override.get(c.name)
        if override is not None:
            if override.version != version:
                note = f"read for {override.version}; read the licence file again"
                results.append(Result(c.name, version, STALE_OVERRIDE, override.licence, note))
                continue
            licence, status, note = override.licence, OVERRIDE, override.source
        else:
            licence, status, note = declared(meta), OK, ""
        if licence is None:
            note = "add an override after reading its licence file"
            results.append(Result(c.name, version, UNKNOWN, None, note))
        elif not is_allowed(licence, policy.allowed):
            results.append(Result(c.name, version, NOT_ALLOWED, licence, note))
        else:
            results.append(Result(c.name, version, status, licence, note))
    return results


def installed_dist(name: str) -> tuple[str, Message] | None:
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return None
    return dist.version, dist.metadata  # type: ignore[return-value]


def export(groups: Iterable[str] = PRODUCT_GROUPS) -> dict[str, Any]:
    """The lock's CycloneDX 1.5 export for the core dependencies and ``groups``."""
    cmd = ["uv", "export", "--format", "cyclonedx1.5", "--frozen", "--no-dev", "--quiet"]
    for g in groups:
        cmd += ["--group", g]
    out = subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def components(sbom: Mapping[str, Any]) -> list[Component]:
    found = []
    for c in sbom["components"]:
        props = {p["name"]: p["value"] for p in c.get("properties", [])}
        found.append(Component(c["name"], c["version"], props.get("uv:package:marker")))
    return found


def with_licences(sbom: dict[str, Any], results: Iterable[Result]) -> dict[str, Any]:
    """The export with each component's licence (``licenses``) and check status."""
    by_key = {(r.name, r.version): r for r in results}
    for c in sbom["components"]:
        r = by_key.get((c["name"], c["version"]))
        if r is None:
            continue
        if r.licence is not None:
            c["licenses"] = [{"expression": r.licence}]
        props = c.setdefault("properties", [])
        props.append({"name": "opticalpitch:licence-status", "value": r.status})
        if r.note:
            props.append({"name": "opticalpitch:licence-note", "value": r.note})
    return sbom


def report(results: Iterable[Result]) -> str:
    lines = [f"{'package':26} {'version':14} {'status':28} licence / note"]
    for r in sorted(results, key=lambda r: (r.status not in FAILING, r.status, r.name)):
        lines.append(
            f"{r.name:26} {r.version:14} {r.status:28} {r.licence or ''} {r.note}".rstrip()
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/licences.py", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check the product install against the policy")
    sbom_cmd = sub.add_parser("sbom", help="write the CycloneDX SBOM with licences")
    sbom_cmd.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    sbom = export()
    results = check(components(sbom), installed_dist, Policy.load())
    failing = [r for r in results if r.status in FAILING]
    if args.command == "check":
        print(report(results))
    else:
        args.out.write_text(json.dumps(with_licences(sbom, results), indent=2) + "\n")
        print(f"wrote {args.out}: {len(results)} components")
    if failing:
        print(f"licence check: {len(failing)} failing", file=sys.stderr)
        return 1
    print("licence check: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
